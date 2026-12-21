"""Accept input under the thread lock. Temporal signals wake the reader after commit."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, replace
from enum import StrEnum
from hashlib import sha256
from uuid import uuid4

from pydantic import StrictInt, TypeAdapter, ValidationError

from actant.infra.blocks import BLOCKS

import actant.runtime.notes as notes
from actant.runtime.addresses import receiving_route
from actant.runtime.carry import Carried
from actant.runtime.interfaces.receipts import Receipt, read_many, read_prefix, replace_many
from actant.runtime.interfaces.stores import LockedThread
import actant.runtime.temporal.generations as generations
from actant.runtime.temporal.types import InboundMessage, ThreadInput
from actant.runtime.types.threads import AgentThread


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
    position: StrictInt
    workflow_id: str
    state: SubmissionState = SubmissionState.ACCEPTED
    execution_id: str | None = None
    run_id: str | None = None
    generation: StrictInt | None = None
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
    # A carried legacy copy can move its matching durable input to an
    # earlier slot. Keep the order of the actual claims until the turn reads them.
    claim_order: StrictInt | None = None


_ENVELOPE = TypeAdapter(Envelope)
_MESSAGE = TypeAdapter(InboundMessage)


def operation_id(agent_id: str, thread_id: str, key: str) -> str:
    """Bound the database key even for long caller IDs and avoid ambiguous concatenation."""
    raw = json.dumps([agent_id, thread_id, key], separators=(",", ":")).encode()
    return "op_" + sha256(raw).hexdigest()


def decode(tx: LockedThread, row: Receipt) -> Envelope:
    """Read every admission against its original address and sequence slot."""
    # The signal type also serves pre-admission histories with no position.
    # Every stored envelope, however, identifies a numbered request.
    message = row.data.get("message")
    if not isinstance(message, dict) or type(message.get("position")) is not int:
        raise ValueError("inconsistent inbox message position")
    try:
        item = _ENVELOPE.validate_python(row.data)
    except ValidationError:
        raise ValueError("inconsistent inbox receipt") from None
    if (
        item.receipt.position < 1
        or item.claim_order is not None
        and item.claim_order < 1
        or item.receipt.generation is not None
        and item.receipt.generation < 1
    ):
        raise ValueError("inconsistent inbox order")
    receipt = item.receipt
    key = item.message.key
    if (
        row.kind != "inbox"
        or (receipt.agent_id, receipt.thread_id) != (tx.agent_id, tx.thread_id)
        or (item.settings.agent_id, item.settings.thread_id) != (tx.agent_id, tx.thread_id)
        or (receipt.request_id, receipt.position, receipt.state)
        != (row.key, row.position, row.state)
        or (item.message.request_id, item.message.position) != (row.key, row.position)
        or (key is None and row.key.startswith("op_"))
        or (key is not None and row.key != operation_id(tx.agent_id, tx.thread_id, key))
    ):
        raise ValueError("inconsistent inbox receipt")
    return item


def subject(tx: LockedThread, row: Receipt) -> MessageReceipt:
    return decode(tx, row).receipt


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
    return subject(tx, row) if row else None


async def pending_spawn(tx: LockedThread) -> MessageReceipt | None:
    """Only a start with duplicate rejection can authorize the first brief."""
    first = await tx.receipts.get("spawn", "first")
    if first is None:
        return None
    receipt = await lookup(tx, str(first.data["request_id"]))
    if receipt is None:
        raise ValueError("missing spawn receipt")
    if receipt.state == SubmissionState.ACCEPTED and not receipt.execution_id:
        return receipt
    return None


async def accepted_message(
    tx: LockedThread, key: str
) -> tuple[MessageReceipt, InboundMessage] | None:
    """Read the actual accepted input and its disposition under the application writer's lock."""
    row = await tx.receipts.get("inbox", operation_id(tx.agent_id, tx.thread_id, key))
    if row is None:
        return None
    saved = decode(tx, row)
    return saved.receipt, saved.message


@dataclass(frozen=True)
class Prepared:
    """Validation is read-only so a caller may handle rejection and keep its transaction."""

    tx: LockedThread
    receipt: MessageReceipt
    rows: tuple[Receipt, ...] = ()

    async def publish(self) -> tuple[MessageReceipt, bool]:
        for row in self.rows:
            await self.tx.receipts.put(row)
        return self.receipt, bool(self.rows)


async def accept(
    tx: LockedThread,
    settings: ThreadInput,
    message: InboundMessage,
    *,
    scope: str,
    workflow_id: str,
) -> tuple[MessageReceipt, bool]:
    pending = await prepare(tx, settings, message, scope=scope, workflow_id=workflow_id)
    return await pending.publish()


def _matches_sandbox(owner: AgentThread | ThreadInput, requested: ThreadInput) -> bool:
    return requested.sandbox_id in (None, owner.sandbox_id) and requested.sandbox_access in (
        None,
        owner.sandbox_access,
    )


async def _established(tx: LockedThread) -> AgentThread | None:
    thread = await tx.threads.get(tx.agent_id, tx.thread_id)
    if (
        thread.active_run_id is not None
        or thread.sandbox_access is not None
        or thread.sandbox_id is not None
        or thread.turn_count
        or await tx.receipts.get("owner", "current")
        or await tx.runs.latest_id(tx.agent_id, tx.thread_id) is not None
    ):
        return thread
    return None


async def _check_sandbox(tx: LockedThread, settings: ThreadInput) -> None:
    if settings.sandbox_id == "":
        raise ValueError("an external sandbox requires a nonempty ID")
    if settings.sandbox_id is None and settings.sandbox_access is None:
        return
    if thread := await _established(tx):
        if not _matches_sandbox(thread, settings):
            raise ValueError("the thread already has a different sandbox or access policy")
        return
    # Any earlier admission could become the opening if its predecessors are withdrawn.
    pending = await tx.receipts.ordered("inbox", state=SubmissionState.ACCEPTED)
    if any(not _matches_sandbox(decode(tx, row).settings, settings) for row in pending):
        raise ValueError("queued work requires a different sandbox or access policy")


async def opening_settings(tx: LockedThread, batch: list[InboundMessage]) -> ThreadInput | None:
    """A retried wake can carry settings for an entirely different, withdrawn request."""
    for message in batch:
        if message.request_id is not None:
            _, item = await _owned(tx, message)
            return item.settings
    return None


async def prepare(
    tx: LockedThread,
    settings: ThreadInput,
    message: InboundMessage,
    *,
    scope: str,
    workflow_id: str,
) -> Prepared:
    """Validate and encode every row before publishing the first one."""
    if (settings.agent_id, settings.thread_id) != (tx.agent_id, tx.thread_id):
        raise ValueError("inbound settings belong to another thread")
    if message.request_id is not None or message.position is not None:
        raise ValueError("the store assigns the request ID and sequence")
    # A dataclass constructor accepts arbitrary values. Validate its fields
    # and the storage vocabulary before persisting a retriable wake.
    message = _MESSAGE.validate_python(vars(message))
    if isinstance(message.content, list):
        BLOCKS.validate_python(message.content)
    key = message.key
    request_id = (
        operation_id(tx.agent_id, tx.thread_id, key) if key is not None else "msg_" + uuid4().hex
    )
    previous = await tx.receipts.get("inbox", request_id)
    if previous is not None:
        saved = decode(tx, previous)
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
        return Prepared(tx, saved.receipt)

    await _check_sandbox(tx, settings)
    head = await tx.receipts.get("sequence", "inbox")
    if head and (head.scope, head.data.get("workflow")) != (scope, workflow_id):
        # This also validates a queue created before the cursor stored its route.
        pending = await tx.receipts.ordered("inbox", state=SubmissionState.ACCEPTED)
        if any(
            (row.scope, decode(tx, row).receipt.workflow_id) != (scope, workflow_id)
            for row in pending
        ):
            raise ValueError("drain the pending inbox before changing its route")
    rows = []
    if message.source == notes.SOURCE:
        rows.append(await notes.binding(tx, message, request_id))
    position = 1 if head is None else head.position + 1
    rows.append(
        Receipt("sequence", "inbox", {"workflow": workflow_id}, position=position, scope=scope)
    )
    receipt = MessageReceipt(tx.agent_id, tx.thread_id, request_id, position, workflow_id)
    message = replace(message, request_id=request_id, position=position)
    rows.append(encode(Envelope(receipt, message, settings), scope=scope, ready_at=time.time()))
    return Prepared(tx, receipt, tuple(rows))


async def _refuse(tx: LockedThread, item: Envelope, scope: str, reason: str) -> None:
    failed = replace(item.receipt, state=SubmissionState.FAILED, reason=reason)
    await notes.withdrawn(tx, item.message)
    await tx.receipts.put(encode(replace(item, receipt=failed), scope=scope))


async def available(tx: LockedThread, offered: list[InboundMessage]) -> list[InboundMessage]:
    """Recover the accepted prefix and refuse grants incompatible with a committed owner."""
    carried = Carried(offered)
    keys = [msg.request_id for msg in offered if msg.request_id and msg.position is not None]
    hints = await read_many(tx.receipts, "inbox", keys)
    bound = 0
    for msg in offered:
        if not msg.request_id or msg.position is None:
            continue
        item = hints.get(msg.request_id)
        if item is None or item.position != msg.position:
            # A stale hint conveys no authority. Retrying the whole local
            # activity would block independent, valid requests behind it.
            continue
        carried.identify(decode(tx, item).message)
        if item.state == SubmissionState.ACCEPTED:
            bound = max(bound, item.position)
    if not bound:
        return carried.messages()
    rows = await read_prefix(tx.receipts, "inbox", state=SubmissionState.ACCEPTED, position=bound)
    route = receiving_route()
    binding: ThreadInput | AgentThread | None = None
    for row in rows:
        item = decode(tx, row)
        if route is not None and route != (row.scope, item.receipt.workflow_id):
            break
        if row.position == 1 and item.message not in offered and await pending_spawn(tx):
            # An unrelated signal may not carry a still-unconfirmed spawn through
            # prefix recovery. The original worker can claim before its RPC returns.
            break
        if carried.conflicts(item.message):
            await _refuse(tx, item, row.scope, "operation key conflicts with a carried message")
            continue
        if binding is None:
            binding = await _established(tx) or item.settings
        if not _matches_sandbox(binding, item.settings):
            if isinstance(binding, ThreadInput):
                # This earlier input might still be cancelled before acquisition.
                break
            await _refuse(
                tx, item, row.scope, "the thread acquired a different sandbox or access policy"
            )
            continue
        carried.select(item.message)
    return carried.messages()


async def _owned(tx: LockedThread, message: InboundMessage) -> tuple[Receipt, Envelope]:
    assert message.request_id is not None
    return _check_input(tx, message, await tx.receipts.get("inbox", message.request_id))


def _check_input(
    tx: LockedThread, message: InboundMessage, row: Receipt | None
) -> tuple[Receipt, Envelope]:
    if row is None:
        raise ValueError("missing accepted input")
    item = decode(tx, row)
    if item.message != message:
        raise ValueError("the claimed message changed")
    return row, item


async def verify_inputs(tx: LockedThread, run_id: str, messages: list[InboundMessage]) -> None:
    """Only a claimed, unread input can enter a fresh model request."""
    durable = [m for m in messages if not m.legacy]
    if not durable:
        return
    owner = await generations.generation(tx, run_id)
    if owner is None or owner.run_id != run_id:
        raise ValueError("missing owner for claimed input")
    rows = await read_many(tx.receipts, "inbox", [m.request_id for m in durable if m.request_id])
    seen: set[str] = set()
    for message in durable:
        if not message.request_id or message.request_id in seen:
            raise ValueError("missing or repeated input identity")
        seen.add(message.request_id)
        row, item = _check_input(tx, message, rows.get(message.request_id))
        r = item.receipt
        if (
            r.state != SubmissionState.CLAIMED
            or r.turn_id is not None
            or (r.run_id, r.generation, r.execution_id)
            != (run_id, owner.number, owner.execution_id)
            or (
                owner.workflow_id
                and (r.workflow_id, row.scope) != (owner.workflow_id, owner.scope)
            )
        ):
            raise ValueError("input belongs to a different owner or turn")


async def _unread(tx: LockedThread, run_id: str) -> list[Envelope]:
    pending: list[Envelope] = []
    for row in await tx.receipts.ordered("inbox", state=SubmissionState.CLAIMED):
        item = decode(tx, row)
        if item.receipt.run_id == run_id and item.receipt.turn_id is None:
            pending.append(item)
    return pending


async def verify_batch(tx: LockedThread, run_id: str, messages: list[InboundMessage]) -> None:
    """Only admissions still unread when this attempt starts belong to this request."""
    pending = await _unread(tx, run_id)
    supplied = [m for m in messages if not m.legacy]
    if any(item.claim_order is None for item in pending):
        # An already open run may predate ordered claims. Membership is
        # verifiable, but inferring order from acceptance can reverse a carry.
        matches = {m.request_id for m in supplied} == {p.receipt.request_id for p in pending}
    else:
        pending.sort(key=lambda item: item.claim_order or 0)
        matches = supplied == [p.message for p in pending]
    if not matches:
        raise ValueError("the turn does not match the outstanding input batch")


async def claim(
    tx: LockedThread,
    batch: list[InboundMessage],
    *,
    run_id: str,
    generation: int,
    execution_id: str | None,
) -> None:
    durable = [m for m in batch if m.request_id is not None]
    if not durable:
        return
    pending = await _unread(tx, run_id)
    last = max((p.claim_order or 0 for p in pending), default=0)
    keys = [m.request_id for m in durable if m.request_id is not None]
    if len(set(keys)) != len(keys):
        raise ValueError("input was already claimed")
    rows = await read_many(tx.receipts, "inbox", keys)
    changes: list[tuple[Receipt, Receipt]] = []
    for index, message in enumerate(durable, start=last + 1):
        assert message.request_id is not None
        row, item = _check_input(tx, message, rows.get(message.request_id))
        if item.receipt.state != SubmissionState.ACCEPTED:
            raise ValueError("input was already claimed")
        receipt = replace(
            item.receipt,
            state=SubmissionState.CLAIMED,
            run_id=run_id,
            generation=generation,
            execution_id=execution_id,
        )
        updated = encode(replace(item, receipt=receipt, claim_order=index), scope=row.scope)
        changes.append((row, updated))
    await replace_many(tx.receipts, changes)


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
    if not messages:
        return
    closing = await tx.receipts.get("closing", run_id)
    for message in messages:
        if message.request_id is None:
            continue
        row, item = await _owned(tx, message)
        r = item.receipt
        if r.state == SubmissionState.CLAIMED and r.run_id == run_id and r.turn_id is None:
            if closing is not None:
                # Selection included this claim. Even if the covered prefix
                # finishes naturally, this input must never start a successor.
                await notes.withdrawn(tx, item.message)
                withdrawn = replace(
                    r, state=SubmissionState.CANCELLED, reason="cancelled before turn"
                )
                await tx.receipts.put(encode(replace(item, receipt=withdrawn), scope=row.scope))
                continue
            receipt = replace(
                r, state=SubmissionState.ACCEPTED, run_id=None, generation=None, execution_id=None
            )
            await tx.receipts.put(
                encode(replace(item, receipt=receipt), scope=row.scope, ready_at=time.time())
            )


async def finish(tx: LockedThread, run_id: str, outcome: str, reason: str | None) -> None:
    """Give claimed work a disposition in the same transaction as the terminal event."""
    for row in await tx.receipts.ordered("inbox", state=SubmissionState.CLAIMED):
        item = decode(tx, row)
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
    item = decode(tx, row)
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
    carried = Carried(offered)
    for msg in offered:
        if msg.legacy:
            continue
        if msg.request_id is None:
            return False
        row = await tx.receipts.get("inbox", msg.request_id)
        if row is None or row.position != msg.position or row.state != SubmissionState.CANCELLED:
            return False
        carried.identify(decode(tx, row).message)
    return bool(offered) and not carried.messages()
