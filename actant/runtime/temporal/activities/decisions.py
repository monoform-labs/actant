"""Coverage belongs to the request that won, even when a retry saw a larger batch."""

from dataclasses import asdict, replace

from pydantic import TypeAdapter

from actant.infra.json_values import fingerprint
from actant.runtime.tool_grants import argument_keys
import actant.runtime.admission as admission
import actant.runtime.effects as effects
from actant.runtime.interfaces.receipts import Receipt
from actant.runtime.interfaces.stores import LockedThread, MessageStore
import actant.runtime.temporal.activities.tool_groups as tool_groups
from actant.runtime.temporal.types import RunTurnInput, TurnResult

_RESULT = TypeAdapter(TurnResult)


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


def _terms(payload: RunTurnInput) -> dict[str, int | None]:
    ordinal = payload.run_turn_index
    if (
        type(payload.text_only_turns) is not int
        or payload.text_only_turns < 0
        or (ordinal is not None and (type(ordinal) is not int or ordinal < 1))
        or type(payload.turn_index) is not int
        or payload.turn_index < 1
    ):
        raise ValueError("invalid turn position or reminder count")
    return {"ordinal": ordinal, "text_only_turns": payload.text_only_turns}


async def _current(tx: LockedThread, payload: RunTurnInput) -> tuple[Receipt | None, int]:
    terms = _terms(payload)
    row = await tx.receipts.get("turn", payload.turn_id)
    if row is None or row.state == "preparing":
        await admission.verify_inputs(tx, payload.run_id, payload.new_messages)
    if row is None:
        return None, 0
    saved = row.data["inputs"]
    if row.data["run_id"] != payload.run_id or row.position != payload.turn_index:
        raise ValueError("a turn cannot change runs or position")
    if "terms" in row.data and row.data["terms"] != terms:
        raise ValueError("the turn ordinal or reminder count changed")
    if not isinstance(saved, list):
        raise ValueError("invalid saved turn inputs")
    common = min(len(saved), len(payload.new_messages))
    if saved[:common] != _inputs(payload)[:common]:
        raise ValueError("a turn retry must preserve the ordered input prefix")
    return row, len(saved)


async def reserve_inputs(tx: LockedThread, payload: RunTurnInput) -> bool:
    """Once the larger batch is stored a smaller attempt can no longer publish."""
    row, count = await _current(tx, payload)
    return await _reserve(tx, payload, row, count)


async def preparing(tx: LockedThread, payload: RunTurnInput) -> bool:
    """A larger retry can supersede a request while the first worker is preparing it."""
    row, count = await _current(tx, payload)
    return row is not None and row.state == "preparing" and count == len(payload.new_messages)


async def _reserve(
    tx: LockedThread, payload: RunTurnInput, row: Receipt | None, count: int
) -> bool:
    if row is not None and (row.state != "preparing" or count > len(payload.new_messages)):
        return False
    if row is None or count < len(payload.new_messages):
        await tx.receipts.put(
            Receipt(
                "turn",
                payload.turn_id,
                {"run_id": payload.run_id, "inputs": _inputs(payload), "terms": _terms(payload)},
                state="preparing",
                position=payload.turn_index,
            )
        )
    return True


async def previous_group_settled(tx: LockedThread, run_id: str) -> bool:
    """Verify the last charged turn before starting another or accepting a normal end."""
    if await effects.open_attempts(tx, run_id):
        return False
    charge = await tx.receipts.get("budget", run_id)
    if charge is None:
        return True
    key = charge.data.get("turn_id")
    if not isinstance(key, str):
        return False
    row = await tx.receipts.get("turn", key)
    if not row or row.state != "answered" or row.data.get("run_id") != run_id:
        return False
    result = _RESULT.validate_python(row.data["result"])
    if result.turn_id != key or result.turn_index != row.position:
        return False
    return await tool_groups.settled(tx, run_id, result)


async def select_turn(tx: LockedThread, payload: RunTurnInput) -> None:
    """A run can advance the slot, but two turn IDs cannot compete for it."""
    selected = await tx.receipts.get("turn_head", payload.run_id)
    if selected is not None and selected.position >= payload.turn_index:
        if (selected.position, selected.data["turn_id"]) != (payload.turn_index, payload.turn_id):
            raise ValueError("the active turn already has a different identity")
        return
    if not await previous_group_settled(tx, payload.run_id):
        raise ValueError("previous tool group is incomplete")
    await tx.receipts.put(
        Receipt(
            "turn_head", payload.run_id, {"turn_id": payload.turn_id}, position=payload.turn_index
        )
    )


async def decision(
    tx: LockedThread, payload: RunTurnInput, *, starting: bool = False
) -> TurnResult | None:
    row, count = await _current(tx, payload)
    if row is None or row.state == "preparing":
        if starting:
            await admission.verify_batch(tx, payload.run_id, payload.new_messages)
            await select_turn(tx, payload)
            if not await _reserve(tx, payload, row, count):
                raise ValueError("a pending turn cannot shorten its input batch")
        return None
    result = _RESULT.validate_python(row.data["result"])
    if count < len(payload.new_messages):
        await _return_suffix(tx, payload, row, count)
    return replace(result, unconsumed=max(0, len(payload.new_messages) - count))


async def _return_suffix(
    tx: LockedThread, payload: RunTurnInput, row: Receipt, count: int
) -> None:
    """Repeated reads may report the same suffix, but must never release a later claim."""
    previous = row.data.get("released", [])
    if not isinstance(previous, list):
        raise ValueError("invalid saved turn suffix")
    released = _inputs(payload)[count:]
    common = min(len(previous), len(released))
    if previous[:common] != released[:common]:
        raise ValueError("a turn retry changed the returned input suffix")
    if len(released) <= len(previous):
        return
    # A new suffix is possible during compaction, before the workflow
    # advances. A later turn owns any newly claimed messages after that.
    await select_turn(tx, payload)
    extra = payload.new_messages[count + len(previous) :]
    await admission.verify_inputs(tx, payload.run_id, extra)
    await admission.release(tx, payload.run_id, extra)
    await tx.receipts.put(replace(row, data={**row.data, "released": released}))


async def decide(
    tx: LockedThread,
    payload: RunTurnInput,
    result: TurnResult,
    *,
    ordinal: int,
    revision: str | None = None,
    offers: dict[str, str] | None = None,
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
    fingerprints = _inputs(payload)
    grants: dict[str, object] = {}
    if result.tool_calls:
        grants["argument_keys"] = await argument_keys(tx, result)
        grants["require_admission"] = True
    if offers is not None and result.tool_calls:
        contracts = {
            call.id: offers[call.name] for call in result.tool_calls if call.name in offers
        }
        grants["contracts"] = contracts
        # Older workers still check the list of permitted IDs.
        grants["permitted"] = list(contracts)
    await tx.receipts.put(
        Receipt(
            "turn",
            payload.turn_id,
            {
                "run_id": payload.run_id,
                "inputs": fingerprints[:count],
                "terms": _terms(payload),
                "released": fingerprints[count:],
                "requests": [item.request_id for item in payload.new_messages[:count]],
                "revision": revision,
                "ordinal": ordinal,
                "result": _RESULT.dump_python(result, mode="json"),
                **grants,
            },
            state="held" if result.held else "answered",
            position=payload.turn_index,
        )
    )
