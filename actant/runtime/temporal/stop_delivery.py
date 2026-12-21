"""Deliver cancellation to an exact execution after reserving its logical run."""

from __future__ import annotations

import asyncio
from dataclasses import replace
from datetime import timedelta

from temporalio.client import (
    Client,
    WorkflowExecutionStatus,
    WorkflowHandle,
    WorkflowUpdateFailedError,
    WorkflowUpdateRPCTimeoutOrCancelledError,
)
from temporalio.service import RPCError, RPCStatusCode

import actant.runtime.stops as stops
from actant.runtime.cancellation import record_cancelled
from actant.runtime.interfaces.stores import RuntimeStores
from actant.runtime.stops import CancellationReceipt, CancellationState
from actant.runtime.temporal.workflow import AgentThreadWorkflow


class _Unverified(Exception):
    pass


async def _pin(
    stores: RuntimeStores, client: Client, stop: CancellationReceipt
) -> CancellationReceipt:
    """For a pre-upgrade projection, a description only locates a candidate."""
    if not stop.run_id:
        raise _Unverified("no recorded run to reserve")
    if stop.execution_id:
        return stop
    if not stop.active:
        raise _Unverified("no recorded execution for a closed run")
    description = await client.get_workflow_handle(stop.workflow_id).describe()
    async with stores.thread_transaction(stop.agent_id, stop.thread_id) as tx:
        current = await stops.lookup(tx, stop.operation_id)
        if current is None:
            raise KeyError(stop.operation_id)
        if current.execution_id or current.terminal:
            return current
        if not await stops.owns(tx, current) or not description.run_id:
            raise _Unverified("owner changed before execution lookup completed")
        return await stops.save(tx, replace(current, execution_id=description.run_id))


async def _closed(handle: WorkflowHandle) -> bool:
    description = await handle.describe()
    return (
        description.run_id == handle.run_id
        and description.status != WorkflowExecutionStatus.RUNNING
        and description.close_time is not None
    )


async def _send(handle: WorkflowHandle, target: CancellationReceipt) -> bool:
    """Return whether the server had already closed the observed execution."""
    assert target.run_id is not None
    reserved = False
    try:
        closed = not target.active and await _closed(handle)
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
        if target.generation is None or not await _closed(handle):
            raise _Unverified("the worker could not reserve the target") from None
    except RPCError as error:
        if (
            error.status != RPCStatusCode.NOT_FOUND
            or (not reserved and target.generation is None)
            or not await _closed(handle)
        ):
            raise
    return True


async def deliver(
    stores: RuntimeStores, client: Client, stop: CancellationReceipt
) -> tuple[CancellationReceipt, bool]:
    """Persist delivery progress without holding a database lock across Temporal RPCs."""
    if stop.terminal:
        return stop, False
    try:
        stop = await _pin(stores, client, stop)
        if stop.terminal:
            return stop, False
        handle = client.get_workflow_handle(stop.workflow_id, run_id=stop.execution_id)
        if stop.state == CancellationState.ACCEPTED:
            return stop, await _closed(handle)
        closed = await _send(handle, stop)
    except (_Unverified, RPCError, TimeoutError) as error:
        async with stores.thread_transaction(stop.agent_id, stop.thread_id) as tx:
            result = await stops.advance(
                tx,
                stop,
                CancellationState.UNRESOLVED,
                reason=str(error) if isinstance(error, _Unverified) else type(error).__name__,
            )
        if isinstance(error, RPCError) and error.status in (
            RPCStatusCode.PERMISSION_DENIED,
            RPCStatusCode.UNAUTHENTICATED,
        ):
            raise
        return result, False

    matched = await record_cancelled(
        stores, stop.agent_id, stop.thread_id, expected_run_id=stop.run_id
    )
    async with stores.thread_transaction(stop.agent_id, stop.thread_id) as tx:
        if not matched:
            return await stops.advance(
                tx, stop, CancellationState.UNRESOLVED, reason="owner changed during delivery"
            ), False
        return await stops.advance(tx, stop, CancellationState.ACCEPTED), closed
