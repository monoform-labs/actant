"""Accept input under the thread lock. Temporal signals wake the reader after commit."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, replace
from enum import StrEnum
from hashlib import sha256
from uuid import uuid4

from pydantic import TypeAdapter

import actant.runtime.notes as notes
from actant.runtime.addresses import receiving_route
from actant.runtime.interfaces.receipts import Receipt
from actant.runtime.interfaces.stores import LockedThread
from actant.runtime.temporal.types import InboundMessage, ThreadInput


class SubmissionState(StrEnum):
    ACCEPTED = "accepted"
    CLAIMED = "claimed"
    COMPLETED = "completed"
    HELD = "held"
    EXHAUSTED = "exhausted"
    CANCELLED = "cancelled"
    FAILED = "failed"


@dataclass(frozen=True)
class MessageReceipt:
    """A stable operation and its disposition, independent of workflow lifetime."""

    agent_id: str
    thread_id: str
    request_id: str
    position: int
    workflow_id: str
    state: SubmissionState = SubmissionState.ACCEPTED
    execution_id: str | None = None
    run_id: str | None = None
    generation: int | None = None
    turn_id: str | None = None
    reason: str | None = None

    @property
    def terminal(self) -> bool:
        return self.state not in (SubmissionState.ACCEPTED, SubmissionState.CLAIMED)


class MessageAlreadyAccepted(ValueError):
    """A caller requiring first acceptance lost the race for this operation."""

    def __init__(self, receipt: MessageReceipt) -> None:
        self.receipt = receipt
        super().__init__(f"operation {receipt.request_id} was already accepted")


class MessageConflict(ValueError):
    """The supplied key already describes a different request."""

    def __init__(self, receipt: MessageReceipt) -> None:
        self.receipt = receipt
        super().__init__(f"operation {receipt.request_id} already has a different payload")


@dataclass(frozen=True)
class Envelope:
    receipt: MessageReceipt
    message: InboundMessage
    settings: ThreadInput


_ENVELOPE = TypeAdapter(Envelope)


def operation_id(agent_id: str, thread_id: str, key: str) -> str:
    """Bound the database key even for long caller IDs and avoid ambiguous concatenation."""
    raw = json.dumps([agent_id, thread_id, key], separators=(",", ":")).encode()
    return "op_" + sha256(raw).hexdigest()


def decode(row: Receipt) -> Envelope:
    return _ENVELOPE.validate_python(row.data)


def encode(item: Envelope, *, scope: str, ready_at: float | None = None) -> Receipt:
    receipt = item.receipt
    return Receipt(
        "inbox",
        receipt.request_id,
        _ENVELOPE.dump_python(item, mode="json"),
        state=receipt.state.value,
        position=receipt.position,
        scope=scope,
        ready_at=ready_at,
    )


async def lookup(tx: LockedThread, request_id: str) -> MessageReceipt | None:
    row = await tx.receipts.get("inbox", request_id)
    return decode(row).receipt if row else None


async def accepted_message(
    tx: LockedThread, key: str
) -> tuple[MessageReceipt, InboundMessage] | None:
    """Read the actual accepted input and its disposition under the application writer's lock."""
    row = await tx.receipts.get("inbox", operation_id(tx.agent_id, tx.thread_id, key))
    if row is None:
        return None
    saved = decode(row)
    return saved.receipt, saved.message


async def accept(
    tx: LockedThread,
    settings: ThreadInput,
    message: InboundMessage,
    *,
    scope: str,
    workflow_id: str,
) -> tuple[MessageReceipt, bool]:
    """Commit a receipt and its wake-up intent alongside any caller-owned projection writes."""
    if (settings.agent_id, settings.thread_id) != (tx.agent_id, tx.thread_id):
        raise ValueError("inbound settings belong to another thread")
    if message.request_id is not None or message.position is not None:
        raise ValueError("the store assigns the request ID and sequence")
    key = message.key
    request_id = (
        operation_id(tx.agent_id, tx.thread_id, key) if key is not None else "msg_" + uuid4().hex
    )
    previous = await tx.receipts.get("inbox", request_id)
    if previous is not None:
        saved = decode(previous)
        original = saved.settings
        if (
            replace(saved.message, request_id=None, position=None) != message
            or saved.receipt.workflow_id != workflow_id
            or previous.scope != scope
            or original.parent_thread_id != settings.parent_thread_id
            or original.sandbox_id != settings.sandbox_id
            or original.sandbox_access != settings.sandbox_access
            or original.context != settings.context
        ):
            raise MessageConflict(saved.receipt)
        return saved.receipt, False

    head = await tx.receipts.get("sequence", "inbox")
    if head and (head.scope, head.data.get("workflow")) != (scope, workflow_id):
        # This also validates a queue created before the cursor stored its route.
        pending = await tx.receipts.ordered("inbox", state=SubmissionState.ACCEPTED)
        if any(
            (row.scope, decode(row).receipt.workflow_id) != (scope, workflow_id) for row in pending
        ):
            raise ValueError("drain the pending inbox before changing its route")
    if message.source == notes.SOURCE:
        await notes.bind(tx, message, request_id)
    position = 1 if head is None else head.position + 1
    await tx.receipts.put(
        Receipt("sequence", "inbox", {"workflow": workflow_id}, position=position, scope=scope)
    )
    receipt = MessageReceipt(tx.agent_id, tx.thread_id, request_id, position, workflow_id)
    message = replace(message, request_id=request_id, position=position)
    await tx.receipts.put(
        encode(Envelope(receipt, message, settings), scope=scope, ready_at=time.time())
    )
    return receipt, True


async def available(tx: LockedThread, offered: list[InboundMessage]) -> list[InboundMessage]:
    """Recover the accepted prefix through the newest valid wake, even if signals reorder."""
    legacy = [m for m in offered if m.request_id is None]
    bound = 0
    for msg in offered:
        if msg.request_id is None:
            continue
        item = await tx.receipts.get("inbox", msg.request_id)
        if item is None or item.position != msg.position:
            raise ValueError("wake does not identify a request for this thread")
        if item.state == SubmissionState.ACCEPTED:
            bound = max(bound, item.position)
    if not bound:
        return legacy
    rows = await tx.receipts.ordered("inbox", state=SubmissionState.ACCEPTED)
    route = receiving_route()
    batch = []
    for row in rows:
        if row.position > bound:
            break
        item = decode(row)
        if route is not None and route != (row.scope, item.receipt.workflow_id):
            break
        batch.append(item.message)
    return [*legacy, *batch]


async def _owned(tx: LockedThread, message: InboundMessage) -> tuple[Receipt, Envelope]:
    assert message.request_id is not None
    row = await tx.receipts.get("inbox", message.request_id)
    if row is None:
        raise ValueError("missing accepted input")
    item = decode(row)
    if item.message != message:
        raise ValueError("the claimed message changed")
    return row, item


async def claim(
    tx: LockedThread,
    batch: list[InboundMessage],
    *,
    run_id: str,
    generation: int,
    execution_id: str | None,
) -> None:
    for message in batch:
        if message.request_id is None:
            continue
        row, item = await _owned(tx, message)
        if item.receipt.state != SubmissionState.ACCEPTED:
            raise ValueError("input was already claimed")
        receipt = replace(
            item.receipt,
            state=SubmissionState.CLAIMED,
            run_id=run_id,
            generation=generation,
            execution_id=execution_id,
        )
        await tx.receipts.put(encode(replace(item, receipt=receipt), scope=row.scope))


async def cover(
    tx: LockedThread,
    run_id: str,
    turn_id: str,
    messages: list[InboundMessage],
    *,
    held: bool,
    reason: str | None,
) -> None:
    for message in messages:
        if message.request_id is None:
            continue
        row, item = await _owned(tx, message)
        original = item.receipt
        if (
            original.state != SubmissionState.CLAIMED
            or original.run_id != run_id
            or original.turn_id not in (None, turn_id)
        ):
            raise ValueError("turn cannot decide another run's input")
        receipt = replace(
            original,
            turn_id=turn_id,
            reason=reason,
            state=SubmissionState.HELD if held else SubmissionState.CLAIMED,
        )
        await tx.receipts.put(encode(replace(item, receipt=receipt), scope=row.scope))


async def release(tx: LockedThread, run_id: str, messages: list[InboundMessage]) -> None:
    """Return the unseen suffix of a retried turn to the next eligible run."""
    for message in messages:
        if message.request_id is None:
            continue
        row, item = await _owned(tx, message)
        r = item.receipt
        if r.state == SubmissionState.CLAIMED and r.run_id == run_id and r.turn_id is None:
            receipt = replace(
                r, state=SubmissionState.ACCEPTED, run_id=None, generation=None, execution_id=None
            )
            await tx.receipts.put(
                encode(replace(item, receipt=receipt), scope=row.scope, ready_at=time.time())
            )


async def finish(tx: LockedThread, run_id: str, outcome: str, reason: str | None) -> None:
    """Give claimed work a disposition in the same transaction as the terminal event."""
    for row in await tx.receipts.ordered("inbox", state=SubmissionState.CLAIMED):
        item = decode(row)
        if item.receipt.run_id != run_id:
            continue
        if outcome == "completed" and item.receipt.turn_id is None:
            await release(tx, run_id, [item.message])
            continue
        await notes.withdrawn(tx, item.message)
        receipt = replace(item.receipt, state=SubmissionState(outcome), reason=reason)
        await tx.receipts.put(encode(replace(item, receipt=receipt), scope=row.scope))


async def cancel_pending(tx: LockedThread, request_id: str) -> MessageReceipt:
    """Disarm an unclaimed wake, including one whose delivery is still in flight."""
    row = await tx.receipts.get("inbox", request_id)
    if row is None:
        raise KeyError(request_id)
    item = decode(row)
    if item.receipt.state != SubmissionState.ACCEPTED:
        return item.receipt
    await notes.withdrawn(tx, item.message)
    receipt = replace(
        item.receipt, state=SubmissionState.CANCELLED, reason="cancelled before claim"
    )
    await tx.receipts.put(encode(replace(item, receipt=receipt), scope=row.scope))
    return receipt


async def all_cancelled(tx: LockedThread, offered: list[InboundMessage]) -> bool:
    """Distinguish withdrawn inputs from harmless retries of other terminal messages."""
    for msg in offered:
        if msg.request_id is None:
            return False
        receipt = await lookup(tx, msg.request_id)
        if receipt is None or receipt.state != SubmissionState.CANCELLED:
            return False
    return bool(offered)
