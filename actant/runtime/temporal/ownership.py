"""Identify the Temporal execution behind a logical agent run."""

from __future__ import annotations

from uuid import UUID

from temporalio import activity
from temporalio.client import WorkflowExecutionDescription, WorkflowExecutionStatus
from temporalio.service import RPCError, RPCStatusCode

from actant.runtime.addresses import delivery_scope
from actant.runtime.interfaces.stores import LockedThread
from actant.runtime.temporal.generations import Generation, SandboxGrant, current, generation
from actant.runtime.temporal.binding import bound_activity
from actant.runtime.temporal.types import ActivityName
from actant.runtime.types.threads import AgentRun, AgentThread, RunStatus, ThreadStatus

_WORKER_ACTIVITIES = frozenset(ActivityName)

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


def verified_status(
    description: WorkflowExecutionDescription,
    *,
    workflow_id: str | None,
    execution_id: str | None,
    scope: str,
) -> WorkflowExecutionStatus | None:
    """Unknown status and contradictory timestamps prove neither liveness nor closure."""
    if (
        not workflow_id
        or not execution_id
        or (description.id, description.run_id) != (workflow_id, execution_id)
        or not _same_scope(description, scope)
    ):
        return None
    if description.status == WorkflowExecutionStatus.RUNNING and description.close_time is None:
        return description.status
    if description.status in _CLOSED and description.close_time is not None:
        return description.status
    return None


def closed_execution(description: WorkflowExecutionDescription, owner: Generation) -> bool:
    return (
        verified_status(
            description,
            workflow_id=owner.workflow_id,
            execution_id=owner.execution_id,
            scope=owner.scope,
        )
        in _CLOSED
    )


def belongs_to_thread(run: AgentRun, thread: AgentThread) -> bool:
    return (run.agent_id, run.thread_id) == (thread.agent_id, thread.id)


def is_active_run(thread: AgentThread, run: AgentRun) -> bool:
    """Check the projections. Worker ownership needs a separate check under the lock."""
    return (
        belongs_to_thread(run, thread)
        and thread.active_run_id == run.id
        and thread.status == ThreadStatus.ACTIVE
        and run.status == RunStatus.ACTIVE
    )


def owns_execution(owner: Generation) -> bool:
    """A start or inbox replay belongs to the original execution on its own route."""
    info = bound_activity()
    if info is None:
        return owner.workflow_id is None and owner.execution_id is None and not owner.scope
    return (
        bool(owner.workflow_id and owner.execution_id)
        and (info.workflow_id, info.workflow_run_id) == (owner.workflow_id, owner.execution_id)
        and owner.scope == delivery_scope(info.namespace, info.task_queue)
    )


async def worker_owns_run(
    tx: LockedThread, run_id: str, *, sandbox_for: AgentThread | None = None
) -> bool:
    """Check the immutable start and the current owner alongside the caller's projection."""
    owner = await current(tx)
    original = await generation(tx, run_id)
    return worker_matches(run_id, owner, original, sandbox_for=sandbox_for)


def worker_matches(
    run_id: str,
    owner: Generation | None,
    original: Generation | None,
    *,
    sandbox_for: AgentThread | None = None,
) -> bool:
    if owner is None:
        # A pre-generation workflow has only the active projection to check.
        return original is None
    if owner != original or owner.run_id != run_id:
        return False
    if sandbox_for is not None and owner.sandbox and owner.sandbox != SandboxGrant.of(sandbox_for):
        return False
    if owns_execution(owner):
        return True
    info = bound_activity()
    if owner.workflow_id or owner.execution_id or owner.scope or info is None:
        return False
    # A local driver may itself run inside an application activity. A
    # scheduled Actant worker cannot take over a local generation.
    return (
        info.activity_type not in _WORKER_ACTIVITIES
        and info.workflow_type != "AgentThreadWorkflow"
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
    info = bound_activity()
    if not previous or info is None:
        return False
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
        verified_status(
            latest, workflow_id=info.workflow_id, execution_id=current, scope=owner.scope
        )
        == WorkflowExecutionStatus.RUNNING
    )
