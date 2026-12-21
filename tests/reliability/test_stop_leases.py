"""Retries use the same target, and only the holder can advance a delivery lease."""

import asyncio
from dataclasses import replace
from unittest.mock import Mock

import pytest
from temporalio.service import RPCError, RPCStatusCode
from runtime_fixtures import legacy_handle
from test_stop_commit import active
from worker_fixtures import wait

from actant.runtime import AgentRuntime, CancellationState
from actant.runtime.types.threads import ThreadStatus


@pytest.mark.parametrize("late", ["error", "success"])
async def test_expired_rpc_cannot_clobber_the_newer_delivery_lease(stores, late):
    runtime, handle = await active(stores)
    arrived = [asyncio.Event() for _ in range(2)]
    release = [asyncio.Event() for _ in range(2)]
    calls = []

    async def cancel():
        index = len(calls)
        calls.append(index)
        if index < 2:
            arrived[index].set()
            await wait(release[index])
        if index == 0 and late == "error":
            raise RPCError("outage", RPCStatusCode.UNAVAILABLE, b"")

    handle.cancel.side_effect = cancel

    async def stop():
        return await runtime.cancel_thread("a", "t", operation_id="retry")

    tasks = [asyncio.create_task(stop())]
    try:
        await wait(arrived[0])
        async with stores.thread_transaction("a", "t") as tx:
            saved = await tx.receipts.get("stop", "retry")
            assert saved
            await tx.receipts.put(replace(saved, ready_at=0))
        tasks.append(asyncio.create_task(stop()))
        await wait(arrived[1])
        async with stores.thread_transaction("a", "t") as tx:
            lease = await tx.receipts.get("stop", "retry")
        release[0].set()
        stale = await tasks[0]
        assert stale.state == CancellationState.REQUESTED and not stale.acknowledged
        async with stores.thread_transaction("a", "t") as tx:
            assert await tx.receipts.get("stop", "retry") == lease
            assert (await tx.threads.get("a", "t")).active_run_id == "run"
        assert await stop() == stale
        release[1].set()
        winner = await tasks[1]
        assert winner.acknowledged and winner.state == CancellationState.ACCEPTED
        assert await stop() == winner
        assert calls == [0, 1]
        handle.describe.assert_not_called()
    finally:
        for event in release:
            event.set()
        await asyncio.gather(*tasks)


async def test_pinning_the_legacy_execution_preserves_its_lease(stores):
    client = Mock()
    runtime = AgentRuntime(client=client, stores=stores)
    thread = await stores.threads.get_or_create("a", "t")
    thread.status, thread.active_run_id = ThreadStatus.ACTIVE, "legacy"
    await stores.threads.update(thread)
    handle = legacy_handle("a", "t", "legacy", "exec")
    client.get_workflow_handle.return_value = handle
    entered, release = asyncio.Event(), asyncio.Event()

    async def pause():
        if not entered.is_set():
            entered.set()
            await wait(release)

    handle.cancel.side_effect = pause

    async def stop():
        return await runtime.cancel_thread("a", "t", operation_id="repeat")

    task = asyncio.create_task(stop())
    try:
        await wait(entered)
        duplicate = await asyncio.wait_for(stop(), 5)
        assert duplicate.execution_id == "exec" and duplicate.state == CancellationState.REQUESTED
        handle.cancel.assert_awaited_once()
        handle.query.assert_awaited_once()
    finally:
        release.set()
        result = await task
    assert result.acknowledged
