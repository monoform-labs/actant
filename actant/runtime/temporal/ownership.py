"""Identify the Temporal execution behind a logical agent run."""

from __future__ import annotations

from uuid import UUID

from temporalio import activity
from temporalio.client import WorkflowExecutionDescription, WorkflowExecutionStatus
from temporalio.service import RPCError, RPCStatusCode

from actant.runtime.addresses import delivery_scope
from actant.runtime.temporal.generations import Generation

_CLOSED = {
    WorkflowExecutionStatus.COMPLETED,
    WorkflowExecutionStatus.FAILED,
    WorkflowExecutionStatus.CANCELED,
    WorkflowExecutionStatus.TERMINATED,
    WorkflowExecutionStatus.CONTINUED_AS_NEW,
    WorkflowExecutionStatus.TIMED_OUT,
}


def _same_scope(description: WorkflowExecutionDescription, scope: str) -> bool:
    return not scope or delivery_scope(description.namespace, description.task_queue) == scope


def closed_execution(description: WorkflowExecutionDescription, owner: Generation) -> bool:
    return (
        bool(owner.workflow_id and owner.execution_id)
        and description.id == owner.workflow_id
        and description.run_id == owner.execution_id
        and description.status in _CLOSED
        and description.close_time is not None
        and _same_scope(description, owner.scope)
    )


def owns_execution(owner: Generation) -> bool:
    """A start or inbox replay belongs to the original execution on its own route."""
    if not activity.in_activity():
        return owner.workflow_id is None and owner.execution_id is None and not owner.scope
    info = activity.info()
    return (
        bool(owner.workflow_id and owner.execution_id)
        and (info.workflow_id, info.workflow_run_id) == (owner.workflow_id, owner.execution_id)
        and owner.scope == delivery_scope(info.namespace, info.task_queue)
    )


def execution_id(run_id: str | None) -> str | None:
    """Decode the public v1 ID shape for display and history inspection."""
    if run_id is None:
        return None
    execution, _, number = run_id.rpartition(".")
    if not number.isdecimal() or number.startswith("0"):
        return None
    try:
        return str(UUID(execution))
    except ValueError:
        return None  # Local, custom and pre-upgrade owners are not verifiable.


async def can_replace(owner: Generation) -> bool:
    """Verify both executions with the server, outside the thread transaction."""
    previous = owner.execution_id
    if not previous or not activity.in_activity():
        return False
    info = activity.info()
    current = info.workflow_run_id
    if (
        not current
        or previous == current
        or not info.workflow_id
        or info.workflow_id != owner.workflow_id
        or (owner.scope and owner.scope != delivery_scope(info.namespace, info.task_queue))
    ):
        return False

    if not hasattr(activity, "client"):
        return False  # Older SDKs cannot verify the previous execution.
    client = activity.client()
    try:
        prior = await client.get_workflow_handle(info.workflow_id, run_id=previous).describe()
        if not closed_execution(prior, owner):
            return False
        latest = await client.get_workflow_handle(info.workflow_id).describe()
    except RPCError as error:
        if error.status in {
            RPCStatusCode.NOT_FOUND,
            RPCStatusCode.PERMISSION_DENIED,
            RPCStatusCode.UNIMPLEMENTED,
        }:
            return False  # An unavailable history is not proof of a matching owner.
        raise
    return (
        latest.id == info.workflow_id
        and latest.run_id == current
        and latest.status == WorkflowExecutionStatus.RUNNING
        and latest.close_time is None
        and _same_scope(latest, owner.scope)
    )
