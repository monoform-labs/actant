"""An asynchronous summary may outlive a run, but only on its original route."""

from dataclasses import asdict, replace

from temporalio import activity
from temporalio.exceptions import ApplicationError

from actant.runtime.addresses import delivery_scope
from actant.runtime.interfaces.receipts import Receipt
from actant.runtime.interfaces.stores import LockedThread
import actant.runtime.temporal.generations as generations
import actant.runtime.temporal.activities.summary_jobs as summary_jobs
from actant.runtime.temporal.activities.decisions import fingerprint
from actant.runtime.temporal.ownership import worker_owns_run
from actant.runtime.temporal.types import (
    ActivityName,
    CompactContextInput,
    CompactionConfig,
    ContextSummary,
)
from actant.runtime.types.threads import RunStatus, ThreadStatus


def _child(owner: generations.Generation) -> bool:
    if owner.workflow_id is None:
        if owner.scope or owner.execution_id:
            return False
        return not activity.in_activity() or activity.info().activity_type not in frozenset(
            ActivityName
        )
    if not activity.in_activity():
        return False
    info = activity.info()
    return (
        info.workflow_id == f"{owner.workflow_id}-summary"
        and info.workflow_type == "ContextSummaryWorkflow"
        and owner.scope == delivery_scope(info.namespace, info.task_queue)
    )


async def live_source(tx: LockedThread, run_id: str) -> bool:
    try:
        run = await tx.runs.get(run_id)
    except KeyError:
        return False
    if (run.agent_id, run.thread_id) != (tx.agent_id, tx.thread_id):
        return False
    if run.status not in (RunStatus.ACTIVE, RunStatus.IDLE, RunStatus.EXHAUSTED):
        return False
    thread = await tx.threads.get(tx.agent_id, tx.thread_id)
    if thread.status == ThreadStatus.CANCELLED or await tx.receipts.get("closing", run_id):
        return False
    owner = await generations.generation(tx, run_id)
    head = await generations.current(tx)
    if head is not None:
        if owner is None or owner.run_id != run_id or head.number < owner.number:
            return False
        if head.number == owner.number and head != owner:
            return False
        if (head.workflow_id, head.scope) != (owner.workflow_id, owner.scope):
            return False
    elif owner is not None:
        return False
    return run.status != RunStatus.ACTIVE or thread.active_run_id == run_id


async def require_job(tx: LockedThread, payload: CompactContextInput) -> None:
    owner = await generations.generation(tx, payload.run_id)
    selected = await summary_jobs.selected(
        tx,
        payload.run_id,
        payload.turn_id,
        summary_jobs.job_id(payload),
        legacy=payload.trigger.source_revision is None,
        background=True,
    )
    if not selected or (owner and not _child(owner)) or not await live_source(tx, payload.run_id):
        raise ApplicationError(
            "background summary no longer belongs to this request",
            type="StaleCompaction",
            non_retryable=True,
        )


def _proof(summary: ContextSummary, config: CompactionConfig) -> str:
    return fingerprint([asdict(summary), asdict(config)])


async def issue(tx: LockedThread, payload: CompactContextInput, summary: ContextSummary) -> None:
    """Select one output without duplicating the provider text in the receipt store."""
    await require_job(tx, payload)
    key = _proof(summary, payload.config)
    job = await tx.receipts.get("background", payload.turn_id)
    if job is None:
        job = Receipt("background", payload.turn_id, {"job": summary_jobs.job_id(payload)})
    if job.data.get("proof", key) != key:
        raise ApplicationError(
            "another summary already won", type="StaleCompaction", non_retryable=True
        )
    await tx.receipts.put(replace(job, data={**job.data, "proof": key}, state="ready"))
    await tx.receipts.put(
        Receipt(
            "ready_summary",
            key,
            {
                "run_id": payload.run_id,
                "turn_id": payload.turn_id,
            },
        )
    )


async def issued(
    tx: LockedThread, run_id: str, summary: ContextSummary, config: CompactionConfig
) -> bool:
    """Check the child result and the receiver. A later run can use the same prefix."""
    key = _proof(summary, config)
    row = await tx.receipts.get("ready_summary", key)
    if row is None:
        return False
    source, turn = str(row.data["run_id"]), str(row.data["turn_id"])
    job = await tx.receipts.get("background", turn)
    if job is None or job.data.get("proof") != key or not await live_source(tx, source):
        return False
    head = await generations.current(tx)
    if head and run_id == head.run_id and await worker_owns_run(tx, run_id):
        return True
    if run_id != source:
        return False
    owner = await generations.generation(tx, source)
    return owner is None or _child(owner)
