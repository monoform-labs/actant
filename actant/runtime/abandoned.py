"""Retire a positively identified closed execution under its original thread lock."""

from dataclasses import replace
import time

from temporalio.client import Client, WorkflowExecutionStatus

import actant.runtime.replies as replies
from actant.runtime.cancellation import repair_calls
from actant.runtime.interfaces.receipts import Due
from actant.runtime.interfaces.stores import LockedThread, RuntimeStores
from actant.runtime.notifications import record_completion
from actant.runtime.temporal.generations import (
    CHECK_INTERVAL,
    Generation,
    InvalidGeneration,
    current,
    generation,
)
from actant.runtime.temporal.ownership import closed_execution
from actant.runtime.temporal.types import RunOutcome
from actant.runtime.types.threads import AgentThread, RunStatus, ThreadStatus


async def check(
    stores: RuntimeStores, client: Client, target: Due, *, scope: str, due_by: float
) -> bool:
    """Only a matching server close is evidence. A timer merely schedules a check."""
    key = target.agent_id, target.thread_id
    async with stores.thread_transaction(*key) as tx:
        row = await tx.receipts.get("owner", target.key)
        if not row or row.scope != scope or row.ready_at is None or row.ready_at > due_by:
            return False
        owner = await current(tx)
        if (
            target.key != "current"
            or not owner
            or not owner.workflow_id
            or not owner.execution_id
            or owner.scope != scope
            or owner.number != row.position
        ):
            raise ValueError("incomplete Temporal ownership evidence")
        claim = replace(row, ready_at=max(time.time(), due_by) + CHECK_INTERVAL)
        await tx.receipts.put(claim)
        if await tx.receipts.get("closing", owner.run_id):
            return False  # Reconcile the stop independently.

    handle = client.get_workflow_handle(owner.workflow_id, run_id=owner.execution_id)
    description = await handle.describe()
    if description.status == WorkflowExecutionStatus.RUNNING:
        return False
    if description.workflow_type != "AgentThreadWorkflow" or not closed_execution(
        description, owner
    ):
        raise ValueError("unverified workflow closure")

    async with stores.thread_transaction(*key) as tx:
        if await tx.receipts.get("owner", "current") != claim:
            return False
        if await tx.receipts.get("closing", owner.run_id):
            return False
        thread = await tx.threads.get(*key)
        if not await retire(tx, thread, owner):
            raise ValueError("inconsistent records for an abandoned run")
        return True


async def retire(tx: LockedThread, thread: AgentThread, owner: Generation) -> bool:
    """Compare the proof's subject to the durable and mutable records before any change."""
    run_id = owner.run_id
    try:
        if owner != await current(tx) or owner != await generation(tx, run_id):
            return False
    except InvalidGeneration:
        return False
    if (
        (thread.agent_id, thread.id) != (tx.agent_id, tx.thread_id)
        or thread.active_run_id != run_id
        or thread.status != ThreadStatus.ACTIVE
        or await tx.receipts.get("completion", run_id)
    ):
        return False
    try:
        run = await tx.runs.get(run_id)
    except KeyError:
        run = None  # The generation and active pointer both survive run retention.
    if run is not None and (
        (run.agent_id, run.thread_id) != (tx.agent_id, tx.thread_id)
        or run.status != RunStatus.ACTIVE
    ):
        return False

    reason = "workflow closed before finalization"
    await repair_calls(
        tx,
        thread,
        await tx.tool_calls.get_by_run(run_id),
        run_id=run_id,
        cancelled=False,
        reason=reason,
    )
    if run is not None:
        await tx.runs.finish(run_id, RunStatus.FAILED, stop_reason=reason)
    await record_completion(tx, run_id, RunOutcome.FAILED.value, reason)
    thread.active_run_id = None
    thread.status = ThreadStatus.FAILED
    await tx.threads.update(thread)
    await replies.at_close(tx, run_id, RunOutcome.FAILED.value)
    return True
