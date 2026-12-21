"""Close cancelled runs and pair their tool calls with durable results."""

from __future__ import annotations

from types import EllipsisType

from actant.runtime.interfaces.receipts import Receipt
import actant.runtime.effects as effects
import actant.runtime.replies as replies
import actant.runtime.resources as resources
from actant.runtime.interfaces.stores import LockedThread, RuntimeStores
from actant.runtime.notifications import record_completion
from actant.runtime.temporal.generations import current, generation, latest_run_id
from actant.runtime.types.threads import AgentThread, RunStatus, ThreadStatus
from actant.tools.calls import ToolCallRecord, ToolCallStatus

#: The result an open tool call is closed with: no tool ran to completion.
CANCELLED_RESULT = {"status": "cancelled", "reason": "session_cancelled"}


def _lost_result(
    unknown: effects.ToolEffect | None,
    *,
    cancelled: bool,
    reason: str | None,
) -> dict[str, object]:
    result: dict[str, object] = (
        dict(CANCELLED_RESULT)
        if cancelled
        else {"error": f"run failed; tool outcome uncertain: {reason or 'unknown'}"}
    )
    if unknown:
        result["metadata"] = {"effect": unknown.state.value, "operation_id": unknown.operation_id}
        result.setdefault("error", "External effect unknown. Verify before repeating.")
    return result


async def repair_calls(
    tx: LockedThread,
    thread: AgentThread,
    records: list[ToolCallRecord],
    *,
    run_id: str | None,
    cancelled: bool,
    reason: str | None = None,
) -> None:
    """Close unresolved calls and publish the winning result for each call."""
    interrupted = await effects.retire_open(tx, run_id) if run_id is not None else {}
    if not records:
        return
    paired = await tx.messages.tool_result_ids(thread.agent_id, thread.id)
    terminal = {ToolCallStatus.COMPLETED, ToolCallStatus.BLOCKED, ToolCallStatus.FAILED}
    for record in sorted(records, key=lambda item: (item.turn_index, item.id)):
        if (record.agent_id, record.thread_id) != (thread.agent_id, thread.id):
            continue
        if run_id is not None and record.run_id != run_id:
            continue
        if record.status not in terminal:
            unknown = interrupted.pop(record.id, None) or await effects.interrupt(tx, record)
            result = _lost_result(unknown, cancelled=cancelled, reason=reason)
            await tx.tool_calls.update_status(
                record.id,
                ToolCallStatus.COMPLETED if cancelled else ToolCallStatus.FAILED,
                result=result,
            )
            # A surviving worker may have finished while we were closing this call.
            record = await tx.tool_calls.get(record.id)
        if record.id in paired:
            continue
        result_to_pair = record.result if record.result is not None else {"error": "No result"}
        if record.id in interrupted:
            # A terminal projection without a settled invocation cannot attest success.
            result_to_pair = _lost_result(
                interrupted[record.id], cancelled=cancelled, reason=reason
            )
        await tx.messages.append_tool_result(
            record.agent_id,
            record.thread_id,
            record.turn_id,
            record.id,
            record.name,
            result_to_pair,
        )


async def record_cancelled(
    stores: RuntimeStores,
    agent_id: str,
    thread_id: str,
    *,
    expected_run_id: str | None | EllipsisType = ...,
) -> bool:
    """Cancel the observed generation, even when its finalizer closed it first.

    An omitted expectation targets the current generation. Explicit None
    matches a thread which has never had a projected run.
    """
    async with stores.thread_transaction(agent_id, thread_id) as tx:
        return await cancel_locked(tx, expected_run_id=expected_run_id)


async def cancel_locked(tx: LockedThread, *, expected_run_id: str | None | EllipsisType) -> bool:
    """Commit the projection alongside the stop receipt in the caller's transaction."""
    agent_id, thread_id = tx.agent_id, tx.thread_id
    thread = await tx.threads.get(agent_id, thread_id)
    observed = await latest_run_id(tx, thread)
    if thread.active_run_id not in (None, observed):
        return False
    if expected_run_id is not ... and expected_run_id != observed:
        return False

    run_id = thread.active_run_id
    owner = await current(tx)
    if owner is not None and (
        owner != await generation(tx, owner.run_id)
        or (run_id is not None) != (thread.status == ThreadStatus.ACTIVE)
    ):
        return False
    if run_id is not None:
        if await tx.receipts.get("completion", run_id):
            return False
        try:
            run = await tx.runs.get(run_id)
        except KeyError:
            pass  # Retention can remove the projection before its calls.
        else:
            if (run.agent_id, run.thread_id) != (
                agent_id,
                thread_id,
            ) or run.status != RunStatus.ACTIVE:
                return False
            await tx.runs.finish(run_id, RunStatus.CANCELLED)
        if owner is None:
            await tx.receipts.put(Receipt("legacy", "cancelled", {"run_id": run_id}))
        records = await tx.tool_calls.get_by_run(run_id)
    elif observed is not None:
        records = await tx.tool_calls.get_by_run(observed)
    else:
        # Older workers could close the run before publishing a result.
        # Include open calls even if the run projection has been retained
        # for less time than the thread's transcript.
        messages = await tx.messages.list_for_thread(agent_id, thread_id)
        calls = {c.id for m in messages if m.role == "assistant" for c in m.tool_calls or []}
        paired = {m.tool_call_id for m in messages if m.role == "tool"}
        pending = {r.id: r for r in await tx.tool_calls.get_open_for_thread(agent_id, thread_id)}
        for call_id in calls - paired - pending.keys():
            try:
                pending[call_id] = await tx.tool_calls.get(call_id)
            except KeyError:
                continue
        records = list(pending.values())

    await repair_calls(tx, thread, records, run_id=observed, cancelled=True)
    if observed is not None:
        await tx.receipts.put(Receipt("closing", observed, {}))
        await resources.request_release(tx, observed)
    if run_id is not None:
        try:
            terminal = await tx.runs.get(run_id)
        except KeyError:
            if owner is not None:
                await record_completion(tx, run_id, "cancelled", "active run projection missing")
        else:
            if terminal.status == RunStatus.CANCELLED:
                await record_completion(tx, run_id, "cancelled", terminal.stop_reason)
    if thread.active_run_id is not None or thread.status != ThreadStatus.CANCELLED:
        thread.active_run_id = None
        thread.status = ThreadStatus.CANCELLED
        await tx.threads.update(thread)
    if observed is not None:
        await replies.at_close(tx, observed, "cancelled")
    return True
