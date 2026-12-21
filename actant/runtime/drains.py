"""Snapshot all work at one admission boundary. Only the active owner needs an RPC."""

from uuid import uuid4

from pydantic import BaseModel, ConfigDict

from actant.infra.json_values import fingerprint
import actant.runtime.stops as stops
import actant.runtime.temporal.generations as generations
import actant.runtime.admission as admission
import actant.runtime.resources as resources
import actant.runtime.effects as effects
from actant.runtime.admission import SubmissionState
from actant.runtime.types.threads import ThreadStatus
from actant.runtime.interfaces.receipts import Receipt
from actant.runtime.interfaces.stores import LockedThread
from actant.runtime.stops import CancellationReceipt


class Drain(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid", frozen=True)

    agent: str
    thread: str
    key: str
    workflow: str
    scope: str
    run_id: str | None
    generation: int | None
    execution: str | None
    position: int
    active: str | None
    active_workflow: str | None
    pending: dict[str, str]


async def read(tx: LockedThread, key: str) -> Drain | None:
    row = await tx.receipts.get("drain", key)
    if row is None:
        return None
    selection = row.data.get("selection")
    if row.data.get("digest") != fingerprint(selection):
        raise ValueError("damaged thread drain selection")
    batch = Drain.model_validate(selection)
    operations = [*batch.pending.values()]
    if batch.active is not None:
        operations.append(batch.active)
    if (
        (batch.agent, batch.thread, batch.key) != (tx.agent_id, tx.thread_id, key)
        or (row.scope, row.position) != (batch.scope, batch.position)
        or len(set(operations)) != len(operations)
        or (
            batch.active is not None
            and not (batch.active and batch.run_id and batch.active_workflow)
        )
    ):
        raise ValueError("inconsistent thread drain")
    return batch


async def targets(tx: LockedThread, batch: Drain) -> tuple[CancellationReceipt, ...]:
    async def require(operation: str) -> CancellationReceipt:
        target = await stops.lookup(tx, operation)
        if target is None or target.scope != batch.scope:
            raise ValueError("missing or mismatched drain target")
        return target

    result = []
    if batch.active:
        active = await require(batch.active)
        if (
            not active.active
            or active.workflow_id != batch.active_workflow
            or active.request_id is not None
            or active.run_id != batch.run_id
            or active.generation != batch.generation
            or batch.execution is not None
            and active.execution_id != batch.execution
        ):
            raise ValueError("drain target belongs to a different owner")
        result.append(active)
    for request, operation in sorted(batch.pending.items()):
        withdrawn = await require(operation)
        if (
            withdrawn.active
            or withdrawn.workflow_id != batch.workflow
            or withdrawn.request_id != request
            or withdrawn.targeted_requests != (request,)
            or withdrawn.run_id is not None
            or withdrawn.state != stops.CancellationState.CONFIRMED
        ):
            raise ValueError("drain target does not prove withdrawal")
        result.append(withdrawn)
    return tuple(result)


def require_route(batch: Drain, workflow: str, scope: str) -> None:
    if (workflow, scope) != (batch.workflow, batch.scope):
        raise ValueError("drain belongs to a different runtime")


async def stage(
    tx: LockedThread, key: str, *, workflow: str, legacy: str, scope: str
) -> tuple[CancellationReceipt, ...]:
    stops.validate_operation(key)
    saved = await read(tx, key)
    if saved:
        require_route(saved, workflow, scope)
        return await targets(tx, saved)

    async def reserve(request: str | None) -> CancellationReceipt:
        operation = uuid4().hex
        if await stops.lookup(tx, operation):
            raise ValueError("drain operation already reserved")
        return await stops.select(
            tx,
            operation_id=operation,
            request_id=request,
            workflow_id=workflow,
            legacy_id=legacy,
            scope=scope,
        )

    thread = await tx.threads.get(tx.agent_id, tx.thread_id)
    head = await generations.current(tx)
    cursor = await tx.receipts.get("sequence", "inbox")
    active = await reserve(None) if thread.active_run_id is not None else None
    pending = await tx.receipts.ordered("inbox", state=SubmissionState.ACCEPTED)
    withdrawn = {row.key: (await reserve(row.key)).operation_id for row in pending}
    batch = Drain(
        agent=tx.agent_id,
        thread=tx.thread_id,
        key=key,
        workflow=workflow,
        scope=scope,
        run_id=await generations.latest_run_id(tx, thread),
        generation=head.number if head else None,
        execution=head.execution_id if head else None,
        position=cursor.position if cursor else 0,
        active=active.operation_id if active else None,
        active_workflow=active.workflow_id if active else None,
        pending=withdrawn,
    )
    selection = batch.model_dump()
    data = {"selection": selection, "digest": fingerprint(selection)}
    await tx.receipts.put(Receipt("drain", key, data, scope=scope, position=batch.position))
    return await targets(tx, batch)


async def _completed(tx: LockedThread, key: str) -> bool:
    batch = await read(tx, key)
    if batch is None:
        raise KeyError(key)
    head = await generations.current(tx)
    thread = await tx.threads.get(tx.agent_id, tx.thread_id)
    cursor = await tx.receipts.get("sequence", "inbox")
    if (
        (cursor.position if cursor else 0) != batch.position
        or (head.number if head else None) != batch.generation
        or (head.execution_id if head else None) != batch.execution
        or await generations.latest_run_id(tx, thread) != batch.run_id
    ):
        raise ValueError("thread advanced after stop selection")
    for target in await targets(tx, batch):
        if not target.terminal or target.unresolved_calls:
            return False
        if target.state == stops.CancellationState.CONFIRMED and not (
            target.cleanup_complete
            and target.descendants_complete
            and (not target.active or target.acknowledged)
        ):
            return False
    for request in batch.pending:
        row = await tx.receipts.get("inbox", request)
        if row is None or row.scope != batch.scope:
            return False
        receipt = admission.subject(tx, row)
        if (
            receipt.state != SubmissionState.CANCELLED
            or receipt.run_id is not None
            or receipt.workflow_id != batch.workflow
        ):
            return False
    return True


async def thread_drained(tx: LockedThread, *, operation_id: str | None = None) -> bool:
    """Prove local quiescence under the application lock, optionally for a staged stop.

    A newer admission or owner invalidates that stop's proof even after it has finished.
    The caller must fence all application writers to keep this observation valid.
    """
    if operation_id is not None and not await _completed(tx, operation_id):
        return False
    thread = await tx.threads.get(tx.agent_id, tx.thread_id)
    if thread.active_run_id is not None or thread.status == ThreadStatus.ACTIVE:
        return False
    for state in SubmissionState.ACCEPTED, SubmissionState.CLAIMED:
        if await tx.receipts.ordered("inbox", state=state):
            return False
    if await tx.tool_calls.get_open_for_thread(tx.agent_id, tx.thread_id):
        return False
    for phase in (
        effects.EffectState.PREPARING,
        effects.EffectState.INVOKING,
        effects.EffectState.UNRESOLVED,
    ):
        if await tx.receipts.ordered("effect", state=phase):
            return False
    for review in await tx.receipts.ordered("effect_review"):
        if await effects.unresolved(tx, review.key):
            return False
    if await stops.awaiting_cleanup(tx):
        return False
    head = await generations.current(tx)
    if head:
        return await resources.cleanup_complete(tx, head.run_id)
    # A pre-upgrade cancellation cannot prove release of its actor.
    return await tx.receipts.get("legacy", "cancelled") is None
