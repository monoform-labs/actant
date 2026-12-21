"""A human answer belongs to one waiting tool and its workflow execution."""

from dataclasses import dataclass

from temporalio.client import Client, WorkflowHandle

from actant.runtime.exceptions import ToolCallNotFoundError, ToolCallNotWaitingError
from actant.runtime.interfaces.stores import RuntimeStores
from actant.runtime.tool_grants import offered
from actant.runtime.temporal.generations import Generation, InvalidGeneration, current, generation
from actant.runtime.temporal.legacy_controls import legacy_candidate
from actant.runtime.types.threads import RunStatus, ThreadStatus
from actant.tools.calls import ToolCallRecord, ToolCallStatus


@dataclass(frozen=True)
class _Target:
    call: ToolCallRecord
    owner: Generation | None
    original: Generation | None


async def _waiting(stores: RuntimeStores, agent: str, thread: str, call_id: str) -> _Target | None:
    async with stores.thread_transaction(agent, thread) as tx:
        try:
            record = await tx.tool_calls.get(call_id)
        except KeyError:
            raise ToolCallNotFoundError(call_id) from None
        if (record.agent_id, record.thread_id, record.id) != (agent, thread, call_id):
            raise ToolCallNotFoundError(call_id)
        if record.status in (
            ToolCallStatus.COMPLETED,
            ToolCallStatus.BLOCKED,
            ToolCallStatus.FAILED,
        ):
            return None
        if record.status is not ToolCallStatus.WAITING:
            raise ToolCallNotWaitingError(call_id, record.status)
        try:
            projection = await tx.threads.get(agent, thread)
            run = await tx.runs.get(record.run_id)
        except KeyError:
            raise ToolCallNotFoundError(call_id) from None
        try:
            owner = await current(tx)
            original = await generation(tx, record.run_id)
        except InvalidGeneration:
            # A damaged owner cannot authorize an answer or a legacy lookup.
            raise ToolCallNotFoundError(call_id) from None
        if (
            projection.status != ThreadStatus.ACTIVE
            or projection.active_run_id != record.run_id
            or run.status != RunStatus.ACTIVE
            or (run.agent_id, run.thread_id, run.id) != (agent, thread, record.run_id)
            or (owner is not None and owner != original)
            or (original is not None and original.run_id != record.run_id)
            or await tx.receipts.get("closing", record.run_id)
            or not await offered(tx, record)
        ):
            raise ToolCallNotFoundError(call_id)
        return _Target(record, owner, original)


async def waiting_workflow(
    stores: RuntimeStores,
    client: Client,
    agent: str,
    thread: str,
    call_id: str,
    *,
    workflow_id: str,
    legacy_id: str,
    scope: str,
) -> WorkflowHandle | None:
    target = await _waiting(stores, agent, thread, call_id)
    if target is None:
        return None
    original = target.original
    if original and (
        original.scope != scope
        or not original.workflow_id
        or original.workflow_id not in (workflow_id, legacy_id)
        or not original.execution_id
    ):
        raise ToolCallNotFoundError(call_id)
    if target.owner and target.owner.workflow_id:
        return client.get_workflow_handle(
            target.owner.workflow_id, run_id=target.owner.execution_id
        )

    # Query ambiguous legacy addresses outside the lock, then verify the same
    # prompt is still waiting. A new generation cannot inherit this decision.
    handle = await legacy_candidate(client, legacy_id, scope, agent, thread, target.call.run_id)
    if (
        handle is None
        or handle.id != legacy_id
        or not handle.run_id
        or (
            original
            and (handle.id, handle.run_id) != (original.workflow_id, original.execution_id)
        )
    ):
        raise ToolCallNotFoundError(call_id)
    checked = await _waiting(stores, agent, thread, call_id)
    if checked is None:
        return None
    if target != checked:
        raise ToolCallNotFoundError(call_id)
    return handle
