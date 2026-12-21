"""Deliver cancellation to an exact execution after reserving its logical run."""

from __future__ import annotations

import asyncio
from dataclasses import replace
from datetime import timedelta

from temporalio.client import (
    Client,
    WorkflowExecutionDescription,
    WorkflowExecutionStatus,
    WorkflowHandle,
    WorkflowUpdateFailedError,
    WorkflowUpdateRPCTimeoutOrCancelledError,
)
from temporalio.service import RPCError, RPCStatusCode

import actant.runtime.stops as stops
from actant.runtime.cancellation import cancel_locked
from actant.runtime.interfaces.stores import RuntimeStores
from actant.runtime.stops import CancellationReceipt, CancellationState
from actant.runtime.temporal.ownership import verified_status
from actant.runtime.temporal.legacy_controls import legacy_candidate
from actant.runtime.temporal.workflow import AgentThreadWorkflow


class _Unverified(Exception):
    pass


def _status(
    description: WorkflowExecutionDescription, stop: CancellationReceipt
) -> WorkflowExecutionStatus:
    status = verified_status(
        description, workflow_id=stop.workflow_id, execution_id=stop.execution_id, scope=stop.scope
    )
    if status is None or description.workflow_type != AgentThreadWorkflow.__name__:
        raise _Unverified("cannot verify the target execution")
    return status


async def _pin(stores: RuntimeStores, client: Client, delivery: stops.Delivery) -> stops.Delivery:
    """For a pre-upgrade projection, a description only locates a candidate."""
    stop = delivery.target
    if not stop.run_id:
        raise _Unverified("no recorded run to reserve")
    if stop.execution_id:
        return delivery
    if not stop.active:
        raise _Unverified("no recorded execution for a closed run")
    if stop.generation is not None:
        raise _Unverified("no Temporal execution for this generation")
    candidate = await legacy_candidate(
        client, stop.workflow_id, stop.scope, stop.agent_id, stop.thread_id, stop.run_id
    )
    if candidate is None or not candidate.run_id:
        raise _Unverified("cannot verify the legacy owner")
    async with stores.thread_transaction(stop.agent_id, stop.thread_id) as tx:
        current, row = await delivery.check(tx)
        if row is None or not await stops.owns(tx, current):
            raise _Unverified("owner changed before execution lookup completed")
        await tx.receipts.put(replace(row, data={**row.data, "execution_id": candidate.run_id}))
        return replace(delivery, target=replace(current, execution_id=candidate.run_id))


async def _closed(handle: WorkflowHandle, target: CancellationReceipt) -> bool:
    return _status(await handle.describe(), target) != WorkflowExecutionStatus.RUNNING


async def _send(handle: WorkflowHandle, target: CancellationReceipt) -> bool:
    """Return whether the server had already closed the observed execution."""
    assert target.run_id is not None
    reserved = False
    try:
        closed = not target.active and await _closed(handle, target)
        if not closed:
            accepted = await handle.execute_update(
                AgentThreadWorkflow.prepare_cancellation,
                target.run_id,
                rpc_timeout=timedelta(seconds=2),
            )
            if not accepted:
                raise _Unverified("execution now owns a different logical run")
            reserved = True
        await handle.cancel()
        return closed
    except WorkflowUpdateRPCTimeoutOrCancelledError:
        task = asyncio.current_task()
        if task is not None and task.cancelling():
            raise asyncio.CancelledError from None
        if target.generation is None:
            raise _Unverified("legacy execution did not confirm the target") from None
        # The worker can consume this after an outage. A delayed signal
        # cannot follow a different logical run within the same execution.
        await handle.signal(AgentThreadWorkflow.cancel_run, target.run_id)
        return False
    except WorkflowUpdateFailedError:
        if target.generation is None or not await _closed(handle, target):
            raise _Unverified("the worker could not reserve the target") from None
    except RPCError as error:
        if (
            error.status != RPCStatusCode.NOT_FOUND
            or (not reserved and target.generation is None)
            or not await _closed(handle, target)
        ):
            raise
    return True


async def deliver(
    stores: RuntimeStores, client: Client, delivery: stops.Delivery
) -> tuple[CancellationReceipt, bool]:
    """Persist delivery progress without holding a database lock across Temporal RPCs."""
    stop = delivery.target
    try:
        delivery = await _pin(stores, client, delivery)
        stop = delivery.target
        handle = client.get_workflow_handle(stop.workflow_id, run_id=stop.execution_id)
        if stop.acknowledged:
            return stop, await _closed(handle, stop)
        closed = await _send(handle, stop)
    except (_Unverified, RPCError, TimeoutError) as error:
        async with stores.thread_transaction(stop.agent_id, stop.thread_id) as tx:
            result = await stops.advance(
                tx,
                delivery,
                CancellationState.UNRESOLVED,
                reason=str(error) if isinstance(error, _Unverified) else type(error).__name__,
            )
        if isinstance(error, RPCError) and error.status in (
            RPCStatusCode.PERMISSION_DENIED,
            RPCStatusCode.UNAUTHENTICATED,
        ):
            raise
        return result, False

    async with stores.thread_transaction(stop.agent_id, stop.thread_id) as tx:
        current, lease = await delivery.check(tx)
        if lease is None:
            return current, False
        if not await stops.owns(tx, stop) or not await cancel_locked(
            tx, expected_run_id=stop.run_id
        ):
            return await stops.advance(
                tx, delivery, CancellationState.UNRESOLVED, reason="owner changed during delivery"
            ), False
        return await stops.advance(tx, delivery, CancellationState.ACCEPTED), closed
