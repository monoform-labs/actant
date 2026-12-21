"""A child reply comes from one persisted completion and its owning turns."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum

import actant.runtime.lineage as lineage
import actant.runtime.admission as admission
import actant.runtime.batches as batches
import actant.runtime.notes as notes
import actant.runtime.replies as replies
from actant.runtime.completion import RunCompletion
from actant.runtime.temporal.types import ThreadInput
from actant.runtime.interfaces.receipts import Receipt
from actant.runtime.interfaces.stores import LockedThread
from actant.runtime.notifications import read_completion, verified_completion
from actant.runtime.snapshot import thread_snapshot
from actant.runtime.temporal.generations import Generation, current, generation
from actant.runtime.types.threads import ThreadStatus


class ReportState(StrEnum):
    READY = "ready"
    UNVERIFIED = "unverified"
    SUPERSEDED = "superseded"
    CLOSED = "closed"
    PENDING = "pending"
    PASSIVE = "passive"
    QUEUED = "queued"


@dataclass(frozen=True)
class ChildReport:
    state: ReportState
    summary: str = ""


async def _answer(child: LockedThread, run_id: str) -> str:
    turns = await child.receipts.ordered("turn", state="answered")
    for turn in reversed(turns):
        if turn.data["run_id"] != run_id:
            continue
        messages = await child.messages.list_for_turn(child.agent_id, child.thread_id, turn.key)
        for message in reversed(messages):
            if (
                message.role == "assistant"
                and isinstance(message.content, str)
                and message.content.strip()
            ):
                return message.content
    return ""


async def _matches_opening(child: LockedThread, owner: Generation, link: lineage.Parent) -> bool:
    key = await batches.opening_key(child, owner)
    opening = await child.receipts.get("inbox", key) if key else None
    if opening is None:
        return False
    receipt = admission.subject(child, opening)
    return (
        (receipt.run_id, receipt.generation, receipt.execution_id)
        == (owner.run_id, owner.number, owner.execution_id)
        and link == await lineage.read(child, "parent", opening.key, position=opening.position)
        and link.matches(await child.threads.get(child.agent_id, child.thread_id))
    )


async def inspect(parent: LockedThread, child: LockedThread, event: RunCompletion) -> ChildReport:
    """Preflight for an expensive harvest. Check again before issuing any wake."""
    if (
        parent.group is not child.group
        or (event.agent_id, event.thread_id) != (child.agent_id, child.thread_id)
        or (parent.agent_id, parent.thread_id) == (child.agent_id, child.thread_id)
    ):
        raise ValueError("expected a locked parent and child")
    row = await child.receipts.get("completion", event.run_id)
    if not row or read_completion(row) != event:
        raise ValueError("child report requires the recorded outcome")
    owner = await generation(child, event.run_id)
    if owner is None or verified_completion(child, row, owner) != event:
        return ChildReport(ReportState.UNVERIFIED)
    link = await lineage.read(child, "lineage", event.run_id, position=owner.number)
    if link is None or link.agent_id is None or not link.run_id or link.generation is None:
        return ChildReport(ReportState.UNVERIFIED)
    if (link.agent_id, link.thread_id) != (parent.agent_id, parent.thread_id):
        raise lineage.LineageConflict("the report targets a different parent")
    sent = await child.receipts.get("report", event.run_id)
    if sent:
        return ChildReport(ReportState(sent.state))
    outcome = await thread_snapshot(child)
    if outcome.busy or outcome.run_id != event.run_id:
        return ChildReport(ReportState.SUPERSEDED)
    if await current(child) != owner or not await _matches_opening(child, owner, link):
        return ChildReport(ReportState.UNVERIFIED)
    head = await current(parent)
    if not head or not await lineage.owns(parent, head.run_id, head.number, link):
        return ChildReport(ReportState.SUPERSEDED)
    thread = await parent.threads.get(parent.agent_id, parent.thread_id)
    if thread.active_run_id not in (None, head.run_id) or head != await generation(
        parent, head.run_id
    ):
        return ChildReport(ReportState.UNVERIFIED)
    if (
        thread.status == ThreadStatus.CANCELLED
        or await parent.receipts.get("closing", head.run_id)
        or await parent.receipts.get("closing", link.run_id)
    ):
        return ChildReport(ReportState.CLOSED)
    return ChildReport(ReportState.READY, await _answer(child, event.run_id))


async def record(
    child: LockedThread, event: RunCompletion, state: ReportState, *, key: str | None = None
) -> None:
    if state == ReportState.READY:
        raise ValueError("a report has not been routed yet")
    if await child.receipts.get("report", event.run_id) is None:
        await child.receipts.put(Receipt("report", event.run_id, {"key": key}, state=state))


async def route(
    parent: LockedThread,
    child: LockedThread,
    event: RunCompletion,
    content: str,
    tag: str,
    settings: ThreadInput,
    *,
    scope: str,
    workflow_id: str,
) -> tuple[ReportState, admission.MessageReceipt | None]:
    """First report wins. Its disposition and any wake are published together."""
    result = await inspect(parent, child, event)
    if result.state == ReportState.UNVERIFIED:
        # No authority to publish a final disposition. A restored link can be retried.
        return result.state, None
    if result.state != ReportState.READY:
        await record(child, event, result.state)
        return result.state, None

    key = "reply/" + admission.operation_id(child.agent_id, child.thread_id, event.run_id)
    if await notes.read_note(parent, key) or await admission.accepted_message(parent, key):
        raise lineage.LineageConflict("reply key already in use")
    note = await notes.post_note(parent, key, content, tag)
    snapshot = await thread_snapshot(parent)
    run_id = snapshot.run_id
    if not run_id:
        raise lineage.LineageConflict("missing parent owner")
    await replies.arm(parent, run_id, note, settings, scope=scope, workflow_id=workflow_id)
    wake = None
    if snapshot.active:
        state = ReportState.PENDING
    else:
        outcome = snapshot.completion.outcome if snapshot.completion else "unknown"
        wake = await replies.at_close(parent, run_id, outcome)
        state = ReportState.QUEUED if wake else ReportState.PASSIVE
    await record(child, event, state, key=key)
    return state, wake
