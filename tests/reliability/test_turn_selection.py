"""Concurrent callers must agree on the identity of an active logical turn."""

import asyncio
from dataclasses import replace
from unittest.mock import AsyncMock

import pytest
from temporalio.exceptions import ApplicationError
from worker_fixtures import context, transcript, wait

from actant.llm.providers.fake import FakeLLM, FakeResponse
from actant.runtime.temporal.activities.runs import RunActivities
from actant.runtime.temporal.types import (
    CompactionConfig,
    InboundMessage,
    RunTurnInput,
    StartRunInput,
)


@pytest.mark.parametrize("measuring", [True, False])
@pytest.mark.parametrize("change", ["id", "text"])
@pytest.mark.parametrize("pause", ["resolution", "model"])
async def test_turn_is_reserved_before_delayed_external_work(stores, change, pause, measuring):
    entered, release = asyncio.Event(), asyncio.Event()

    async def delay():
        if not entered.is_set():
            entered.set()
            await wait(release)

    class Model(FakeLLM):
        async def complete(self, *args, **kwargs):
            if pause == "model":
                await delay()
            return await super().complete(*args, **kwargs)

    model = Model([FakeResponse(text="reply")] * 3)
    gate = AsyncMock(return_value=None)
    ctx = context(stores, model, turn_gate=gate)
    runs = RunActivities(ctx)
    await runs.start_run(StartRunInput("a", "t", "r", 5))
    original = ctx.resolve_agent
    assert original

    async def resolve(*args, **kwargs):
        if pause == "resolution":
            await delay()
        return await original(*args, **kwargs)

    ctx.resolve_agent = resolve
    payload = RunTurnInput(
        "a",
        "t",
        "r",
        "original",
        1,
        [InboundMessage("work")],
        context_compaction=CompactionConfig() if measuring else None,
    )
    other = (
        replace(payload, turn_id="other")
        if change == "id"
        else replace(payload, new_messages=[InboundMessage("different")])
    )
    task = asyncio.create_task(runs.run_turn(payload))
    try:
        await wait(entered)
        with pytest.raises(ApplicationError):
            await runs.run_turn(other)
    finally:
        release.set()
        result = await task
    assert result.stop_reason is None
    assert await transcript(stores) == [("user", "work"), ("assistant", "reply")]
    assert len(model.calls) == gate.await_count == 1
    assert await runs.run_turn(payload) == result
    assert (await stores.runs.get("r")).turn_count == 1
