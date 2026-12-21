"""The original local task can outlive both its run row and its cancellation."""

import asyncio
from unittest.mock import AsyncMock

import pytest
from test_retention import prune
from worker_fixtures import PausedModel, context, wait

from actant.runtime import resources
from actant.runtime.cancellation import record_cancelled
from actant.runtime.local import LocalThreadRuntime
from actant.runtime.temporal.types import InboundMessage, ThreadInput


@pytest.mark.parametrize("preempted", [False, True])
@pytest.mark.parametrize("pruned", [False, True])
@pytest.mark.parametrize("finish", ["interrupt", "answer", "successor"])
async def test_local_worker_acknowledges_only_its_own_retirement(
    stores, preempted, pruned, finish
):
    model = PausedModel()
    hook = AsyncMock()
    runtime = LocalThreadRuntime(context(stores, model, run_completion_handler=hook))
    payload = ThreadInput("a", "t")
    task = asyncio.create_task(runtime.run(payload, [InboundMessage("go")]))
    try:
        await wait(model.entered[0])
        [first] = await stores.runs.list_for_thread("a", "t")
        if pruned:
            await prune(stores, first.id)
        if preempted:
            assert await record_cancelled(stores, "a", "t", expected_run_id=first.id)
        if finish == "successor":
            later = await LocalThreadRuntime(context(stores)).run(
                payload, [InboundMessage("next")]
            )
            assert later.outcome == ("completed" if preempted else "failed")
    finally:
        if finish == "interrupt":
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await asyncio.wait_for(task, 5)
        else:
            model.release_all()
            await asyncio.wait_for(task, 5)
        model.release_all()
    cancelled = preempted or finish == "interrupt"
    hook.assert_awaited_once()
    assert hook.await_args
    event = hook.await_args.args[0]
    assert event.run_id == first.id and (event.outcome == "cancelled") == cancelled
    async with stores.thread_transaction("a", "t") as tx:
        thread = await tx.threads.get("a", "t")
        assert thread.active_run_id is None
        if preempted and finish == "successor":
            assert thread.status == "idle" and thread.turn_count == 1
        else:
            assert await resources.cleanup_complete(tx, first.id)
        retirement = await tx.receipts.get("retirement", first.id)
        witness = await tx.receipts.get("worker_cleanup", first.id)
        if cancelled:
            assert retirement and retirement.state == "released"
            assert witness and witness.position == retirement.position == 1
        else:
            assert not retirement and not witness
