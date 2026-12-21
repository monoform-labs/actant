"""Live observers are interruptible after the cancellation releases the worker."""

import asyncio

import pytest
from worker_fixtures import PausedModel, context, wait

from actant.runtime import resources
from actant.runtime.local import LocalThreadRuntime
from actant.runtime.temporal.types import InboundMessage, ThreadInput


@pytest.mark.parametrize("cancel", [False, True])
async def test_live_observer_never_blocks_local_cleanup(stores, cancel):
    model = PausedModel()
    seen = []
    entered, release = asyncio.Event(), asyncio.Event()

    class Listener:
        async def publish(self, channel, event):
            if event["type"] != "complete":
                return
            seen.append(event["data"])
            entered.set()
            await wait(release)

    driver = LocalThreadRuntime(context(stores, model, event_sink=Listener()))
    task = asyncio.create_task(driver.run(ThreadInput("a", "t"), [InboundMessage("go")]))
    try:
        await wait(model.entered[0])
        if cancel:
            task.cancel()
        else:
            model.release_all()
        await wait(entered)
        task.cancel()
        done, _ = await asyncio.wait({task}, timeout=0.25)
        [run] = await stores.runs.list_for_thread("a", "t")
        async with stores.thread_transaction("a", "t") as tx:
            clean = await resources.cleanup_complete(tx, run.id)
    finally:
        release.set()
        model.release_all()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(task, 3)
    assert done and clean
    assert len(seen) == 1 and seen[0]["run_id"] == run.id
    assert seen[0]["success"] == (not cancel)
    assert run.status == ("cancelled" if cancel else "idle")
