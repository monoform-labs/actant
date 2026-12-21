"""A surviving local task must report the event that actually closed its run."""

import asyncio
from unittest.mock import AsyncMock

import pytest
from test_retention import prune
from worker_fixtures import PausedModel, context, transcript, wait

from actant.runtime.cancellation import record_cancelled
from actant.runtime.local import LocalThreadRuntime
from actant.runtime.temporal.types import InboundMessage, ThreadInput


@pytest.mark.parametrize("successor", [False, True])
@pytest.mark.parametrize("pruned", [False, True])
async def test_late_local_answer_returns_its_own_cancelled_outcome(stores, successor, pruned):
    model = PausedModel()
    hook = AsyncMock()
    local = LocalThreadRuntime(context(stores, model, run_completion_handler=hook))
    payload = ThreadInput("a", "t")
    running = asyncio.create_task(local.run(payload, [InboundMessage("old")]))
    try:
        await wait(model.entered[0])
        [old] = await stores.runs.list_for_thread("a", "t")
        assert await record_cancelled(stores, "a", "t", expected_run_id=old.id)
        if pruned:
            await prune(stores, old.id)
        if successor:
            later = await LocalThreadRuntime(context(stores)).run(payload, [InboundMessage("new")])
            assert later.outcome == "completed" and later.turn_count == 1
    finally:
        model.release_all()
        result = await asyncio.wait_for(running, 5)
    assert result.outcome == "cancelled" and result.stop_reason is None and result.turn_count == 0
    hook.assert_awaited_once()
    assert hook.await_args is not None
    event = hook.await_args.args[0]
    assert event.run_id == old.id and event.outcome == "cancelled"
    assert not await local.retry_completion("a", "t", old.id)
    expected = [("user", "old")] + ([("user", "new"), ("assistant", "ok")] if successor else [])
    assert await transcript(stores) == expected
    assert (await stores.threads.get("a", "t")).turn_count == int(successor)
