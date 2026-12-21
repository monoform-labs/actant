"""Retrying a model turn cannot change its ordinal or the finish reminder count."""

import asyncio
from dataclasses import replace

import pytest
from temporalio.exceptions import ApplicationError
from worker_fixtures import PausedModel, context, wait

from actant.runtime.temporal.activities.runs import RunActivities
from actant.runtime.temporal.types import RunTurnInput, StartRunInput


@pytest.mark.parametrize("stage", ["preparing", "answered"])
@pytest.mark.parametrize("change", ["ordinal", "missing", "bool", "reminders"])
async def test_same_turn_id_cannot_change_its_budget_terms(stores, stage, change):
    model = PausedModel()
    model.release[1].set()
    runs = RunActivities(context(stores, model))
    await runs.start_run(StartRunInput("a", "t", "r", 2))
    thread = await stores.threads.get("a", "t")
    # Simulate a retained history gap. Both ordinals alone would be plausible.
    await stores.threads.update(replace(thread, turn_count=3))
    original = RunTurnInput("a", "t", "r", "turn", 4, run_turn_index=1)
    changed = {
        "ordinal": replace(original, run_turn_index=2),
        "missing": replace(original, run_turn_index=None),
        "bool": replace(original, run_turn_index=True),
        "reminders": replace(original, text_only_turns=1),
    }[change]
    task = asyncio.create_task(runs.run_turn(original))
    try:
        await wait(model.entered[0])
        if stage == "answered":
            model.release_all()
            await task
        with pytest.raises(ApplicationError):
            await runs.run_turn(changed)
    finally:
        model.release_all()
        winner = await task
    assert await runs.run_turn(original) == winner
    assert len(model.calls) == 1 and (await stores.runs.get("r")).turn_count == 1
