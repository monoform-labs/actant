"""Resolve pre-generation controls only after an exact query of the pinned workflow."""

from datetime import timedelta

from temporalio.client import (
    Client,
    WorkflowExecutionStatus,
    WorkflowHandle,
    WorkflowQueryFailedError,
    WorkflowQueryRejectedError,
)

from actant.runtime.temporal.ownership import verified_status
from actant.runtime.temporal.workflow import AgentThreadWorkflow


async def legacy_candidate(
    client: Client,
    workflow_id: str,
    scope: str,
    agent_id: str,
    thread_id: str,
    run_id: str,
) -> WorkflowHandle | None:
    """The old address could alias any of several agent and thread pairs."""
    deadline = timedelta(seconds=5)
    candidate = await client.get_workflow_handle(workflow_id).describe(rpc_timeout=deadline)
    status = verified_status(
        candidate, workflow_id=workflow_id, execution_id=candidate.run_id, scope=scope
    )
    if (
        status != WorkflowExecutionStatus.RUNNING
        or candidate.workflow_type != AgentThreadWorkflow.__name__
    ):
        return None
    handle = client.get_workflow_handle(workflow_id, run_id=candidate.run_id)
    try:
        state = await handle.query(AgentThreadWorkflow.get_state, rpc_timeout=deadline)
    except (WorkflowQueryFailedError, WorkflowQueryRejectedError):
        return None
    if state.cancelled or (state.agent_id, state.thread_id, state.current_run_id) != (
        agent_id,
        thread_id,
        run_id,
    ):
        return None
    return handle
