"""Coverage belongs to the request that won, even when a retry saw a larger batch."""

from dataclasses import asdict, replace
from hashlib import sha256
import json

from pydantic import TypeAdapter

import actant.runtime.admission as admission
from actant.runtime.interfaces.receipts import Receipt
from actant.runtime.interfaces.stores import LockedThread, MessageStore
from actant.runtime.temporal.types import RunTurnInput, TurnResult

_RESULT = TypeAdapter(TurnResult)


def fingerprint(value: object) -> str:
    return sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


class ContextChanged(Exception):
    """Another writer changed which rows would be sent to the model."""


async def require_revision(messages: MessageStore, payload: RunTurnInput, expected: str) -> None:
    current = await messages.context_ids(
        payload.agent_id, payload.thread_id, compact=payload.context_compaction is not None
    )
    if fingerprint(current) != expected:
        raise ContextChanged


def _inputs(payload: RunTurnInput) -> list[str]:
    # Older messages have no ID. Scope a position to its original turn and
    # require the complete envelope to match, even for identical text.
    return [
        fingerprint([payload.run_id, payload.turn_id, i, asdict(m)])
        for i, m in enumerate(payload.new_messages)
    ]


async def _current(tx: LockedThread, payload: RunTurnInput) -> tuple[Receipt | None, int]:
    row = await tx.receipts.get("turn", payload.turn_id)
    if row is None:
        return None, 0
    saved = row.data["inputs"]
    if row.data["run_id"] != payload.run_id or row.position != payload.turn_index:
        raise ValueError("a turn cannot change runs or position")
    if not isinstance(saved, list):
        raise ValueError("invalid saved turn inputs")
    common = min(len(saved), len(payload.new_messages))
    if saved[:common] != _inputs(payload)[:common]:
        raise ValueError("a turn retry must preserve the ordered input prefix")
    return row, len(saved)


async def reserve_inputs(tx: LockedThread, payload: RunTurnInput) -> bool:
    """Once the larger batch is stored a smaller attempt can no longer publish."""
    row, count = await _current(tx, payload)
    if row is not None and (row.state != "preparing" or count > len(payload.new_messages)):
        return False
    if row is None or count < len(payload.new_messages):
        await tx.receipts.put(
            Receipt(
                "turn",
                payload.turn_id,
                {"run_id": payload.run_id, "inputs": _inputs(payload)},
                state="preparing",
                position=payload.turn_index,
            )
        )
    return True


async def decision(tx: LockedThread, payload: RunTurnInput) -> TurnResult | None:
    row, count = await _current(tx, payload)
    if row is None or row.state == "preparing":
        return None
    result = _RESULT.validate_python(row.data["result"])
    await admission.release(tx, payload.run_id, payload.new_messages[count:])
    return replace(result, unconsumed=max(0, len(payload.new_messages) - count))


async def decide(
    tx: LockedThread,
    payload: RunTurnInput,
    result: TurnResult,
    *,
    ordinal: int,
    revision: str | None = None,
    unconsumed: int = 0,
) -> None:
    """The caller holds the same lock for writing the transcript and counters."""
    count = len(payload.new_messages) - unconsumed
    await admission.cover(
        tx,
        payload.run_id,
        payload.turn_id,
        payload.new_messages[:count],
        held=result.held,
        reason=result.stop_reason,
    )
    await admission.release(tx, payload.run_id, payload.new_messages[count:])
    await tx.receipts.put(
        Receipt(
            "turn",
            payload.turn_id,
            {
                "run_id": payload.run_id,
                "inputs": _inputs(payload)[:count],
                "requests": [item.request_id for item in payload.new_messages[:count]],
                "revision": revision,
                "ordinal": ordinal,
                "result": _RESULT.dump_python(result, mode="json"),
            },
            state="held" if result.held else "answered",
            position=payload.turn_index,
        )
    )
