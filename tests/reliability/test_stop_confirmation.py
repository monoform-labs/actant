"""Observe the difference between asking, acceptance and completed cleanup."""

import asyncio

from temporalio.client import WorkflowHandle
from temporalio.service import RPCError, RPCStatusCode
from worker_fixtures import PausedModel, context, wait, worker

from actant.runtime import CancellationState, SubmissionState
from test_v2_cancel import terminal


async def test_reserved_stop_confirms_only_after_cleanup_and_never_follows_retry(stores):
    model = PausedModel()
    entered, release = asyncio.Event(), asyncio.Event()

    async def block(_):
        entered.set()
        await wait(release)

    async with worker(context(stores, model, cancel_children=block)) as (runtime, send):
        try:
            first = await send("first")
            await wait(model.entered[0])
            stop = await runtime.cancel_thread("a", "t", operation_id="first")
            assert stop.state == CancellationState.ACCEPTED
            assert not stop.cleanup_complete
            await wait(entered)
            assert await runtime.cancellation_receipt("a", "t", "first") == stop
            release.set()
            assert await terminal(first) == "cancelled"
            confirmed = await runtime.cancellation_receipt("a", "t", "first")
            assert confirmed and confirmed.state == CancellationState.CONFIRMED
            assert confirmed.cleanup_complete and confirmed.descendants_complete
            assert confirmed.execution_id == first.run_id and confirmed.generation == 1
            assert len(confirmed.targeted_requests) == 1
            request = await runtime.message_receipt(
                "a", "t", request_id=confirmed.targeted_requests[0]
            )
            assert request and request.state == SubmissionState.CANCELLED
            second = await send("second")
            await wait(model.entered[1])
            assert await runtime.cancel_thread("a", "t", operation_id="first") == confirmed
            model.release_all()
            assert await terminal(second) == "stopped"
            idle = await runtime.cancel_thread("a", "t")
            assert idle.state == CancellationState.ALREADY_FINISHED
            assert idle.reason == "completed" and idle.generation == 2
        finally:
            model.release_all()
            release.set()


async def test_lost_cancel_reply_cannot_undo_worker_confirmation(stores, monkeypatch):
    model = PausedModel()

    async def children(_):
        return None

    async with worker(context(stores, model, cancel_children=children)) as (runtime, send):
        handle = await send("first")
        await wait(model.entered[0])
        cancel = WorkflowHandle.cancel

        async def lost(target, **kwargs):
            await cancel(target, **kwargs)
            assert await terminal(handle) == "cancelled"
            raise RPCError("reply lost", RPCStatusCode.UNAVAILABLE, b"")

        monkeypatch.setattr(WorkflowHandle, "cancel", lost)
        try:
            result = await runtime.cancel_thread("a", "t", operation_id="lost")
            assert result.state == CancellationState.CONFIRMED
            assert await runtime.cancellation_receipt("a", "t", "lost") == result
        finally:
            model.release_all()


async def test_duplicate_stop_during_server_outage_then_recover_the_same_target(
    stores, monkeypatch
):
    from dataclasses import replace
    from actant.runtime import AgentRuntime

    model = PausedModel()
    entered, reply = asyncio.Event(), asyncio.Event()
    cancel = WorkflowHandle.cancel
    attempts = []

    async def drop_first(target, **kwargs):
        attempts.append(target.run_id)
        if len(attempts) == 1:
            entered.set()
            await wait(reply)
            raise RPCError("unavailable", RPCStatusCode.UNAVAILABLE, b"")
        await cancel(target, **kwargs)

    monkeypatch.setattr(WorkflowHandle, "cancel", drop_first)
    async with worker(context(stores, model)) as (runtime, send):
        handle = await send("first")
        await wait(model.entered[0])

        async def request():
            return await runtime.cancel_thread("a", "t", operation_id="same")

        task = asyncio.create_task(request())
        try:
            await wait(entered)
            duplicate = await asyncio.wait_for(request(), 3)
            assert duplicate.state == CancellationState.REQUESTED
            assert attempts == [handle.run_id]
            reply.set()
            uncertain = await task
            assert uncertain.state == CancellationState.UNRESOLVED
            assert (await runtime.get_state("a", "t")).current_run_id == uncertain.run_id
            async with stores.thread_transaction("a", "t") as tx:
                row = await tx.receipts.get("stop", "same")
                assert row and row.ready_at
                await tx.receipts.put(replace(row, ready_at=0))
            fresh = AgentRuntime(client=runtime.client, stores=stores, config=runtime.config)
            assert await fresh.reconcile_pending() == 1
            assert await terminal(handle) == "cancelled"
            confirmed = await request()
            assert confirmed.state == CancellationState.CONFIRMED
            assert attempts == [handle.run_id, handle.run_id]
            assert await fresh.reconcile_pending() == 0
        finally:
            reply.set()
            model.release_all()
            await task
