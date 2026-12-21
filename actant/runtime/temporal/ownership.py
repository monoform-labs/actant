"""Identify the Temporal execution behind a logical agent run."""

from __future__ import annotations

from uuid import UUID

from temporalio import activity
from temporalio.client import WorkflowExecutionStatus
from temporalio.service import RPCError, RPCStatusCode

from actant.runtime.temporal.generations import Generation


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
    ):
        return False

    if not hasattr(activity, "client"):
        return False  # Older SDKs cannot verify the previous execution.
    client = activity.client()
    try:
        prior = await client.get_workflow_handle(info.workflow_id, run_id=previous).describe()
        if prior.id != info.workflow_id or prior.run_id != previous or prior.close_time is None:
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
    )
