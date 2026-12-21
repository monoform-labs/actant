"""A logical run ID alone cannot authorize a model call or finalization."""

import asyncio
from dataclasses import replace
from unittest.mock import AsyncMock

import pytest
from temporalio.testing import ActivityEnvironment
from worker_fixtures import context, transcript, wait

from actant.llm.providers.fake import FakeLLM, FakeResponse
from actant.runtime.temporal.activities.runs import RunActivities
from actant.runtime.temporal.types import (
    FinalizeRunInput,
    InboundMessage,
    RunTurnInput,
    StartRunInput,
)


async def displace(stores, *, current):
    async with stores.thread_transaction("a", "t") as tx:
        saved = (
            await tx.receipts.get("owner", "current")
            if current
            else await tx.receipts.get("generation", "r")
        )
        assert saved
        await tx.receipts.put(replace(saved, data={**saved.data, "execution_id": "replaced"}))


@pytest.mark.parametrize("operation", ["run_turn", "finalize_run"])
@pytest.mark.parametrize(
    "change",
    [
        "workflow_id",
        "workflow_run_id",
        "task_queue",
        "namespace",
        "local",
        "worker_to_local",
        "head",
        "original",
        "control",
    ],
)
async def test_only_bound_worker_can_advance_the_run(stores, change, operation):
    model = FakeLLM([FakeResponse(text="reply")])
    sink = AsyncMock()
    ctx = context(stores, model, event_sink=sink)
    runs = RunActivities(ctx)
    owner = ActivityEnvironment()
    worker = ActivityEnvironment()
    worker.info = replace(owner.info, activity_type=operation, workflow_type="AgentThreadWorkflow")
    start = StartRunInput("a", "t", "r", 5)
    if change == "worker_to_local":
        await runs.start_run(start)
    else:
        await owner.run(runs.start_run, start)
    if change in {"head", "original"}:
        await displace(stores, current=change == "head")
    if change in {"workflow_id", "workflow_run_id", "task_queue", "namespace"}:
        worker.info = replace(worker.info, **{change: "different"})
    resolve = AsyncMock(wraps=ctx.resolve_agent)
    ctx.resolve_agent = resolve
    if operation == "run_turn":
        turn = RunTurnInput("a", "t", "r", "turn", 1, [InboundMessage("question")])
        result = (
            await runs.run_turn(turn)
            if change == "local"
            else await worker.run(runs.run_turn, turn)
        )
        if change == "control":
            assert len(model.calls) == 1 and result.stop_reason is None
            return
        assert result.stop_reason and not model.calls
    else:
        end = FinalizeRunInput("a", "t", "r", "failed", 0, "failed")
        if change == "local":
            await runs.finalize_run(end)
        else:
            await worker.run(runs.finalize_run, end)
        if change == "control":
            assert (await stores.runs.get("r")).status == "failed"
            return
    resolve.assert_not_awaited()
    sink.publish.assert_not_awaited()
    assert await transcript(stores) == []
    assert (await stores.threads.get("a", "t")).active_run_id == "r"
    async with stores.thread_transaction("a", "t") as tx:
        assert not await tx.receipts.ordered("turn")
        assert not await tx.receipts.ordered("completion")


@pytest.mark.parametrize("pause", ["resolve", "listener", "model"])
async def test_change_in_ownership_during_external_work(stores, pause):
    entered, release = asyncio.Event(), asyncio.Event()

    async def paused(*args, **kwargs):
        entered.set()
        await wait(release)

    class Model(FakeLLM):
        async def complete(self, *args, **kwargs):
            if pause == "model":
                await paused()
            return await super().complete(*args, **kwargs)

    model = Model([FakeResponse(text="invalid")])
    sink = AsyncMock()
    ctx = context(stores, model, event_sink=sink)
    runs = RunActivities(ctx)
    owner = ActivityEnvironment()
    await owner.run(runs.start_run, StartRunInput("a", "t", "r", 4))
    if pause == "listener":
        sink.publish.side_effect = paused
    elif pause == "resolve":
        original = ctx.resolve_agent
        assert original

        async def slow(*args, **kwargs):
            await paused()
            return await original(*args, **kwargs)

        ctx.resolve_agent = slow

    payload = RunTurnInput(
        "a", "t", "r", "turn", 1, [InboundMessage("question")] if pause == "resolve" else []
    )
    attempt = asyncio.create_task(owner.run(runs.run_turn, payload))
    try:
        await wait(entered)
        await displace(stores, current=True)
    finally:
        release.set()
        result = await attempt
    assert result.stop_reason and await transcript(stores) == []
    assert len(model.calls) == int(pause == "model")
    assert (await stores.threads.get("a", "t")).turn_count == 0
