"""Ordered context updates that cannot by themselves start work."""

from dataclasses import dataclass, replace

from pydantic import TypeAdapter

from actant.runtime.interfaces.receipts import Receipt
from actant.runtime.interfaces.stores import LockedThread
from actant.runtime.temporal.types import InboundMessage

SOURCE = "actant.note"


@dataclass(frozen=True)
class Note:
    """First submission wins. Check the returned content and tag before using the result."""

    key: str
    content: str
    tag: str
    position: int
    request_id: str | None = None
    message_id: str | None = None


_NOTE = TypeAdapter(Note)


def _row(note: Note) -> Receipt:
    state = "recorded" if note.message_id else "admitted" if note.request_id else "pending"
    return Receipt(
        "note",
        note.key,
        _NOTE.dump_python(note, mode="json"),
        state=state,
        position=note.position,
    )


async def _save(tx: LockedThread, note: Note) -> Note:
    await tx.receipts.put(_row(note))
    return note


async def read_note(tx: LockedThread, key: str) -> Note | None:
    row = await tx.receipts.get("note", key)
    return _NOTE.validate_python(row.data) if row else None


async def post_note(tx: LockedThread, key: str, content: str, tag: str) -> Note:
    """Queue a passive text update for the next turn. A retry reads the original note."""
    if not key or not tag:
        raise ValueError("a passive note requires a key and a tag")
    if saved := await read_note(tx, key):
        return saved
    last = await tx.receipts.get("sequence", "notes")
    position = last.position + 1 if last else 1
    await tx.receipts.put(Receipt("sequence", "notes", {}, position=position))
    return await _save(tx, Note(key, content, tag, position))


async def pending_notes(tx: LockedThread) -> list[Note]:
    return [
        _NOTE.validate_python(row.data)
        for row in await tx.receipts.ordered("note", state="pending")
    ]


async def admitted_note(tx: LockedThread) -> Note | None:
    rows = await tx.receipts.ordered("note", state="admitted")
    if not rows:
        return None
    [row] = rows
    return _NOTE.validate_python(row.data)


async def flush(tx: LockedThread) -> None:
    """Called only at turn boundaries or when idle, never inside a tool group."""
    for note in await pending_notes(tx):
        record = await tx.messages.append_user(
            tx.agent_id, tx.thread_id, note.content, tag=note.tag
        )
        await _save(tx, replace(note, message_id=record.id))


async def record_notes(tx: LockedThread) -> None:
    """Publish pending notes without a wake when a closed thread should stay closed."""
    if (await tx.threads.get(tx.agent_id, tx.thread_id)).active_run_id:
        raise ValueError("cannot append passive notes during a run")
    if await admitted_note(tx):
        raise ValueError("cannot overtake the admitted note")
    await flush(tx)


async def binding(tx: LockedThread, message: InboundMessage, request_id: str) -> Receipt:
    """A single wake can authorize the first queued note. Later ones follow it in order."""
    if (await tx.threads.get(tx.agent_id, tx.thread_id)).active_run_id:
        raise ValueError("cannot wake a running thread with a note")
    pending = await pending_notes(tx)
    if not pending or await admitted_note(tx):
        raise ValueError("expected pending notes without an outstanding wake")
    first = pending[0]
    if (message.key, message.content, message.tag) != (first.key, first.content, first.tag):
        raise ValueError("a wake must identify the first pending note")
    return _row(replace(first, request_id=request_id))


async def projected(tx: LockedThread, message: InboundMessage, message_id: str) -> None:
    if message.source != SOURCE or not message.request_id:
        return
    note = await read_note(tx, message.key or "")
    if (
        not note
        or note.request_id != message.request_id
        or note.message_id not in (None, message_id)
    ):
        raise ValueError("message does not match the admitted note")
    await _save(tx, replace(note, message_id=message_id))


async def withdrawn(tx: LockedThread, message: InboundMessage) -> None:
    """Cancelling or failing a wake cannot erase a report that arrived before it."""
    if message.source != SOURCE or not message.request_id:
        return
    note = await read_note(tx, message.key or "")
    if not note or note.request_id != message.request_id:
        raise ValueError("missing note for an admitted wake")
    if note.message_id is None:
        await _save(tx, replace(note, request_id=None))
        if not (await tx.threads.get(tx.agent_id, tx.thread_id)).active_run_id:
            await flush(tx)
