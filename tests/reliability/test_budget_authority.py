"""A retained budget and the workflow ordinal bound fresh model turns."""

import asyncio
from dataclasses import replace
from unittest.mock import AsyncMock

import pytest
from temporalio.exceptions import ApplicationError
from worker_fixtures import PausedModel, context, wait, transcript

from actant.llm.providers.fake import FakeLLM, FakeResponse
from actant.runtime.temporal.activities.runs import RunActivities
from actant.runtime.temporal.types import InboundMessage, RunTurnInput, StartRunInput


@pytest.mark.parametrize(
    "change",
    [
        "implicit",
        "explicit",
        "jump",
        "negative",
        "zero",
        "bool",
        "float",
        "repeat",
        "raise_limit",
        "lost_count",
        "negative_count",
        "control",
    ],
)
async def test_invalid_budget_is_rejected_before_resolution_or_input(stores, change):
    model = FakeLLM([FakeResponse(text="ok")] * 2)
    gate = AsyncMock(return_value=None)
    ctx = context(stores, model, turn_gate=gate)
    runs = RunActivities(ctx)
    limit = 1 if change in {"implicit", "explicit", "raise_limit", "lost_count"} else 4
    await runs.start_run(StartRunInput("a", "t", "r", limit))
    first = RunTurnInput("a", "t", "r", "one", 1, [InboundMessage("one")], run_turn_index=1)
    saved = await runs.run_turn(first)
    assert await runs.run_turn(first) == saved
    run = await stores.runs.get("r")
    if change == "raise_limit":
        await stores.runs.update(replace(run, max_turns=5))
    elif change in {"lost_count", "negative_count"}:
        await stores.runs.update(replace(run, turn_count=0 if change == "lost_count" else -1))
    ordinal = {
        "implicit": None,
        "explicit": 2,
        "raise_limit": 2,
        "jump": 3,
        "negative": -1,
        "zero": 0,
        "bool": True,
        "float": 2.5,
        "repeat": 1,
        "control": 2,
    }.get(change)
    second = replace(
        first,
        turn_id="two",
        turn_index=2,
        new_messages=[InboundMessage("two")],
        run_turn_index=ordinal,
    )
    resolve = AsyncMock(wraps=ctx.resolve_agent)
    ctx.resolve_agent = resolve
    if change == "control":
        await runs.run_turn(second)
        assert len(model.calls) == 2 and (await stores.runs.get("r")).turn_count == 2
        return
    with pytest.raises(ApplicationError):
        await runs.run_turn(second)
    assert await transcript(stores) == [("user", "one"), ("assistant", "ok")]
    assert len(model.calls) == 1 and gate.await_count == 1
    resolve.assert_not_awaited()
    async with stores.thread_transaction("a", "t") as tx:
        assert await tx.receipts.get("turn", "two") is None


@pytest.mark.parametrize("change", ["count", "limit"])
async def test_budget_must_still_be_valid_when_the_provider_returns(stores, change):
    model = PausedModel()
    runs = RunActivities(context(stores, model))
    await runs.start_run(StartRunInput("a", "t", "r", 1))
    pending = asyncio.create_task(runs.run_turn(RunTurnInput("a", "t", "r", "turn", 1)))
    try:
        await wait(model.entered[0])
        run = await stores.runs.get("r")
        await stores.runs.update(
            replace(run, turn_count=1) if change == "count" else replace(run, max_turns=3)
        )
    finally:
        model.release_all()
    with pytest.raises(ApplicationError):
        await pending
    assert not await transcript(stores)
    assert (await stores.threads.get("a", "t")).turn_count == 0
