"""A pending child note may need one wake when the last parent turn has already read its input."""

from dataclasses import replace

from pydantic import TypeAdapter

import actant.runtime.admission as admission
import actant.runtime.lineage as lineage
import actant.runtime.notes as notes
from actant.runtime.interfaces.receipts import Receipt
from actant.runtime.interfaces.stores import LockedThread
from actant.runtime.temporal.generations import Generation, current, generation
from actant.runtime.temporal.types import InboundMessage, ThreadInput
from actant.runtime.types.threads import ThreadStatus

_SETTINGS = TypeAdapter(ThreadInput)


async def inherit(tx: LockedThread, owner: Generation, opening: list[InboundMessage]) -> None:
    """An independent new request breaks the chain, even in the same opening batch."""
    if len(opening) != 1 or opening[0].source != notes.SOURCE or not opening[0].request_id:
        return
    origin = await tx.receipts.get("reply_origin", opening[0].request_id)
    if not origin or origin.position != owner.number - 1:
        return
    previous = await generation(tx, str(origin.data["run"]))
    if previous is None or previous.number != origin.position:
        raise lineage.LineageConflict("missing owner of an automatic reply")
    await tx.receipts.put(
        Receipt(
            "reply_chain",
            owner.run_id,
            {"from": previous.run_id},
            position=await lineage.first_owner(tx, previous),
        )
    )


async def arm(
    tx: LockedThread,
    run_id: str,
    note: notes.Note,
    settings: ThreadInput,
    *,
    scope: str,
    workflow_id: str,
) -> None:
    """Only a direct parent may resume itself. A nested task needs its own coordinator."""
    thread = await tx.threads.get(tx.agent_id, tx.thread_id)
    owner = await current(tx)
    if not owner or owner.run_id != run_id or thread.parent_thread_id is not None:
        raise lineage.LineageConflict("reply requires the recorded top-level parent")
    if (owner.scope and owner.scope != scope) or (
        owner.workflow_id and owner.workflow_id != workflow_id
    ):
        raise lineage.LineageConflict("reply targets a different runtime")
    # Notes are consumed in order. If this latest one was read, all earlier
    # child replies were read as well.
    await tx.receipts.put(
        Receipt(
            "reply",
            run_id,
            {
                "note": note.key,
                "workflow": workflow_id,
                "settings": _SETTINGS.dump_python(settings, mode="json"),
            },
            state="pending",
            position=owner.number,
            scope=scope,
        )
    )


async def retire(tx: LockedThread, run_id: str) -> None:
    """A replacing execution already has input. Keep the note without an extra wake."""
    intent = await tx.receipts.get("reply", run_id)
    if intent and intent.state == "pending":
        await tx.receipts.put(replace(intent, state="settled"))


async def at_close(tx: LockedThread, run_id: str, outcome: str) -> admission.MessageReceipt | None:
    """The result, idle transition and any needed wake share one commit."""
    intent = await tx.receipts.get("reply", run_id)
    if not intent or intent.state != "pending":
        return None
    owner = await current(tx)
    thread = await tx.threads.get(tx.agent_id, tx.thread_id)
    if (
        not owner
        or (owner.run_id, owner.number) != (run_id, intent.position)
        or thread.active_run_id
    ):
        raise lineage.LineageConflict("only the closing parent can consume its reply")
    await tx.receipts.put(replace(intent, state="settled"))
    pending = await notes.pending_notes(tx)
    if not any(note.key == intent.data["note"] for note in pending):
        return None
    if await tx.receipts.ordered(
        "inbox", state=admission.SubmissionState.ACCEPTED
    ) or await notes.admitted_note(tx):
        return None  # the next explicit input will carry the pending context
    if (
        outcome != "completed"
        or thread.status != ThreadStatus.IDLE
        or await tx.receipts.get("closing", run_id)
    ):
        await notes.record_notes(tx)
        return None
    first = pending[0]
    settings = _SETTINGS.validate_python(intent.data["settings"])
    receipt, created = await admission.accept(
        tx,
        settings,
        InboundMessage(first.content, tag=first.tag, key=first.key, source=notes.SOURCE),
        scope=intent.scope,
        workflow_id=str(intent.data["workflow"]),
    )
    if not created:
        raise admission.MessageConflict(receipt)
    await tx.receipts.put(
        Receipt("reply_origin", receipt.request_id, {"run": run_id}, position=owner.number)
    )
    await lineage.attach(
        tx,
        receipt,
        created=True,
        thread_id=None,
        parent=None,
        run_id=None,
        turn_id=None,
        tool_call_id=None,
    )
    return receipt
