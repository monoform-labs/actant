"""A human answer belongs to one waiting tool and its workflow execution."""

from temporalio.client import Client, WorkflowHandle

from actant.runtime.exceptions import ToolCallNotFoundError, ToolCallNotWaitingError
from actant.runtime.interfaces.stores import RuntimeStores
from actant.runtime.temporal.generations import current
from actant.runtime.temporal.legacy_controls import legacy_candidate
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

    handle = await legacy_candidate(client, legacy_id, scope, agent, thread, record.run_id)
    if handle is None:
        raise ToolCallNotFoundError(call_id)
    return handle
