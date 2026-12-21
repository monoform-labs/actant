"""A human answer belongs to one waiting tool and its workflow execution."""

from datetime import timedelta

from temporalio.client import Client, WorkflowHandle, WorkflowExecutionStatus

from actant.runtime.exceptions import ToolCallNotFoundError, ToolCallNotWaitingError
from actant.runtime.interfaces.stores import RuntimeStores
from actant.runtime.temporal.generations import current
from actant.runtime.temporal.workflow import AgentThreadWorkflow
from actant.tools.calls import ToolCallStatus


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
    queue: str,
) -> WorkflowHandle | None:
    async with stores.thread_transaction(agent, thread) as tx:
        try:
            record = await tx.tool_calls.get(call_id)
        except KeyError:
            raise ToolCallNotFoundError(call_id) from None
        if (record.agent_id, record.thread_id) != (agent, thread):
            raise ToolCallNotFoundError(call_id)
        if record.status in (
            ToolCallStatus.COMPLETED,
            ToolCallStatus.BLOCKED,
            ToolCallStatus.FAILED,
        ):
            return None
        if record.status is not ToolCallStatus.WAITING:
            raise ToolCallNotWaitingError(call_id, record.status)
        projection = await tx.threads.get(agent, thread)
        if projection.active_run_id != record.run_id or await tx.receipts.get(
            "closing", record.run_id
        ):
            raise ToolCallNotFoundError(call_id)
        owner = await current(tx)
        if owner:
            if (
                owner.run_id != record.run_id
                or owner.scope != scope
                or not owner.workflow_id
                or owner.workflow_id not in (workflow_id, legacy_id)
                or not owner.execution_id
            ):
                raise ToolCallNotFoundError(call_id)
            return client.get_workflow_handle(owner.workflow_id, run_id=owner.execution_id)

    # A pre-upgrade projection lacks an execution ID. Check a pinned candidate,
    # outside the lock, before sending anything to a potentially ambiguous ID.
    deadline = timedelta(seconds=5)
    candidate = await client.get_workflow_handle(legacy_id).describe(rpc_timeout=deadline)
    if (
        not candidate.run_id
        or candidate.task_queue != queue
        or candidate.status != WorkflowExecutionStatus.RUNNING
    ):
        raise ToolCallNotFoundError(call_id)
    handle = client.get_workflow_handle(legacy_id, run_id=candidate.run_id)
    state = await handle.query(AgentThreadWorkflow.get_state, rpc_timeout=deadline)
    if state.cancelled or (state.agent_id, state.thread_id, state.current_run_id) != (
        agent,
        thread,
        record.run_id,
    ):
        raise ToolCallNotFoundError(call_id)
    return handle
