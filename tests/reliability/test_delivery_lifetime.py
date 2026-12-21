"""Release only a failed attempt, including cancellation and synchronous callback errors."""

import asyncio
from dataclasses import replace
from unittest.mock import Mock

import pytest
from temporalio.testing import ActivityEnvironment
from worker_fixtures import context, wait

from actant.runtime import AgentRuntime, ActivityTimeouts, TemporalRuntimeConfig
from actant.runtime.temporal.activities.runs import RunActivities
from actant.runtime.temporal.types import FinalizeRunInput, StartRunInput


@pytest.mark.parametrize("mode", ["task", "sync", "async"])
async def test_interrupted_local_delivery_is_immediately_retryable_by_its_owner(stores, mode):
    started = asyncio.Event()
    seen = []

    async def callback(event):
        if len(seen) == 1:
            if mode == "async":
                raise RuntimeError("lost")
            started.set()
            await asyncio.Event().wait()

    def handler(event):
        seen.append(event.delivery_id)
        if mode == "sync" and len(seen) == 1:
            raise RuntimeError("lost")
        return callback(event)

    runs = RunActivities(context(stores, run_completion_handler=handler))
    await runs.start_run(StartRunInput("a", "t", "r", 4))
    await runs.finalize_run(FinalizeRunInput("a", "t", "r", "completed", 0))
    task = asyncio.create_task(runs.deliver_completion("a", "t", "r", scope=""))
    if mode == "task":
        await wait(started)
        task.cancel()
    with pytest.raises(asyncio.CancelledError if mode == "task" else RuntimeError):
        await task
    assert await runs.deliver_completion("a", "t", "r", scope="")
    assert seen == ["r", "r"]
    assert not await runs.deliver_completion("a", "t", "r", scope="")


@pytest.mark.parametrize("timeout", [2.0, 1200.0])
async def test_recovery_lease_covers_the_configured_timeout(stores, timeout):
    import time

    deadlines = []

    async def handler(completion):
        async with stores.thread_transaction("a", "t") as tx:
            row = await tx.receipts.get("completion", "r")
            assert row and row.state == "sending" and row.ready_at
            deadlines.append(row.ready_at)

    runs = RunActivities(context(stores, run_completion_handler=handler))
    owner = ActivityEnvironment()
    await owner.run(runs.start_run, StartRunInput("a", "t", "r", 4))
    await owner.run(runs.finalize_run, FinalizeRunInput("a", "t", "r", "completed", 0))
    async with stores.thread_transaction("a", "t") as tx:
        row = await tx.receipts.get("completion", "r")
        assert row
        await tx.receipts.put(replace(row, ready_at=0))
    rt = AgentRuntime(
        client=Mock(namespace=owner.info.namespace),
        stores=stores,
        run_completion_handler=handler,
        config=TemporalRuntimeConfig(
            task_queue=owner.info.task_queue, activity_timeouts=ActivityTimeouts(tool_s=timeout)
        ),
    )
    start = time.time()
    assert await rt.reconcile_pending() == 1
    assert start + timeout + 5 <= deadlines[0] <= time.time() + timeout + 5


@pytest.mark.parametrize("first_end", ["lost", "success", "cancel"])
async def test_settlement_cannot_displace_a_newer_attempt(stores, first_end):
    entered, release = asyncio.Event(), asyncio.Event()
    attempts = []

    async def handler(event):
        attempts.append(event.delivery_id)
        if len(attempts) == 1:
            entered.set()
            await release.wait()
            if first_end == "lost":
                raise TimeoutError("late failure")

    runs = RunActivities(context(stores, run_completion_handler=handler))
    await runs.start_run(StartRunInput("a", "t", "r", 3))
    await runs.finalize_run(FinalizeRunInput("a", "t", "r", "completed", 0))
    first = asyncio.create_task(runs.deliver_completion("a", "t", "r", scope=""))
    try:
        await wait(entered)
        async with stores.thread_transaction("a", "t") as tx:
            row = await tx.receipts.get("completion", "r")
            assert row and row.state == "sending"
            await tx.receipts.put(replace(row, ready_at=0))
        assert await runs.deliver_completion("a", "t", "r", scope="")
        async with stores.thread_transaction("a", "t") as tx:
            winner = await tx.receipts.get("completion", "r")
            assert winner and winner.state == "delivered"
    finally:
        if first_end == "cancel":
            first.cancel()
        release.set()
        [result] = await asyncio.gather(first, return_exceptions=True)
    if first_end == "success":
        assert result is False
    else:
        assert isinstance(
            result, asyncio.CancelledError if first_end == "cancel" else TimeoutError
        )
    assert attempts == ["r", "r"]
    async with stores.thread_transaction("a", "t") as tx:
        assert await tx.receipts.get("completion", "r") == winner
