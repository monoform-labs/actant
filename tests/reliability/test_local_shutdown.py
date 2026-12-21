"""The cancelling caller owns its cleanup even if shutdown is repeated."""

import asyncio
from unittest.mock import AsyncMock

import pytest
from worker_fixtures import PausedModel, context, wait

from actant.runtime.local import LocalThreadRuntime
from actant.runtime.temporal.types import InboundMessage, ThreadInput


@pytest.mark.parametrize("boundary", ["finalize", "release"])
async def test_repeated_cancel_joins_the_same_local_cleanup(stores, monkeypatch, boundary):
    model = PausedModel()
    hook = AsyncMock()
    runtime = LocalThreadRuntime(context(stores, model, run_completion_handler=hook))
    entered, release, finished = asyncio.Event(), asyncio.Event(), asyncio.Event()
    owner, method = (
        (runtime._runs, "close_run") if boundary == "finalize" else (runtime, "retry_release")
    )
    original = getattr(owner, method)

    async def pause(*args, **kwargs):
        entered.set()
        await wait(release)
        result = await original(*args, **kwargs)
        finished.set()
        return result

    monkeypatch.setattr(owner, method, pause)
    task = asyncio.create_task(runtime.run(ThreadInput("a", "t"), [InboundMessage("go")]))
    try:
        await wait(model.entered[0])
        task.cancel("initial")
        await wait(entered)
        task.cancel("shutdown")
        early, _ = await asyncio.wait({task}, timeout=0.1)
    finally:
        release.set()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(task, 3)
        await wait(finished)
        model.release_all()
    assert not early
    [run] = await stores.runs.list_for_thread("a", "t")
    assert run.status == "cancelled"
    assert not (await stores.threads.get("a", "t")).active_run_id
    async with stores.thread_transaction("a", "t") as tx:
        row = await tx.receipts.get("retirement", run.id)
        assert row and row.state == "released"
    hook.assert_awaited_once()


async def test_cancellation_during_notification_keeps_a_retryable_event(stores):
    model = PausedModel()
    entered, release, ended = asyncio.Event(), asyncio.Event(), asyncio.Event()
    calls = []

    async def slow(event):
        calls.append(event.run_id)
        if len(calls) == 1:
            entered.set()
            try:
                await wait(release)
            finally:
                ended.set()

    driver = LocalThreadRuntime(context(stores, model, run_completion_handler=slow))
    task = asyncio.create_task(driver.run(ThreadInput("a", "t"), [InboundMessage("go")]))
    try:
        await wait(model.entered[0])
        task.cancel()
        await wait(entered)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(task, 3)
        assert ended.is_set()
        [run] = await stores.runs.list_for_thread("a", "t")
        assert run.status == "cancelled"
        async with stores.thread_transaction("a", "t") as tx:
            row = await tx.receipts.get("retirement", run.id)
            assert row and row.state == "released"
        assert await driver.retry_completion("a", "t", run.id)
        assert calls == [run.id, run.id]
    finally:
        release.set()
        model.release_all()
