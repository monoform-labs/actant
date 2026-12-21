"""Persist the selection made by a start or interleaved inbox claim."""

from pydantic import StrictInt, TypeAdapter, ValidationError

from actant.runtime.admission import decode
from actant.runtime.interfaces.receipts import Receipt
from actant.runtime.interfaces.stores import LockedThread
from actant.runtime.temporal.generations import Generation
from actant.runtime.temporal.types import InboundMessage

_LEGACY = TypeAdapter(list[tuple[StrictInt, InboundMessage]])


def _requests(row: Receipt, run_id: str) -> list[str] | None:
    keys = row.data.get("requests")
    if (
        row.data.get("run_id") != run_id
        or not isinstance(keys, list)
        or not all(isinstance(key, str) and key for key in keys)
        or len(set(keys)) != len(keys)
    ):
        return None
    return keys


async def opening_key(tx: LockedThread, owner: Generation) -> str | None:
    """First durable member, whether the opening was expanded or stored by reference."""
    if owner.started.opening is not None:
        return next((m.request_id for m in owner.started.opening if m.request_id), None)
    row = await tx.receipts.get("opening", owner.run_id)
    keys = _requests(row, owner.run_id) if row else None
    return keys[0] if keys else None


def selection(kind: str, key: str, run_id: str, messages: list[InboundMessage]) -> Receipt:
    """Keep durable input by reference. Only legacy messages lack an inbox record."""
    legacy = [(i, m) for i, m in enumerate(messages) if m.legacy]
    return Receipt(
        kind,
        key,
        {
            "run_id": run_id,
            "requests": [m.request_id for m in messages if m.request_id is not None],
            "legacy": _LEGACY.dump_python(legacy, mode="json"),
        },
    )


async def restore(
    tx: LockedThread, saved: Receipt, run_id: str, offered: list[InboundMessage]
) -> list[InboundMessage]:
    keys = _requests(saved, run_id)
    if keys is None:
        raise ValueError("inbox batch changed ownership")
    result: list[InboundMessage] = []
    if "legacy" not in saved.data:
        # Older batches only stored durable keys, after a legacy prefix.
        result.extend(m for m in offered if m.legacy)
    for key in keys:
        row = await tx.receipts.get("inbox", key)
        if row is None:
            raise ValueError("missing inbox batch member")
        item = decode(tx, row)
        result.append(item.message)
    previous = -1
    try:
        legacy = _LEGACY.validate_python(saved.data.get("legacy", []))
    except ValidationError:
        raise ValueError("invalid saved legacy input") from None
    for index, message in legacy:
        if not message.legacy or not previous < index <= len(result):
            raise ValueError("invalid legacy input position")
        result.insert(index, message)
        previous = index
    return result
