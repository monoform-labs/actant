"""Store APIs and worker starts agree on the minimum turn budget."""

import pytest
from worker_fixtures import context

from actant.runtime.temporal.activities.runs import RunActivities
from actant.runtime.temporal.types import StartRunInput


@pytest.mark.parametrize("requested", [-3, 0, 1, 5])
async def test_budget_floor_is_stable_on_create_and_replay(stores, requested):
    expected = max(1, requested)
    await stores.threads.get_or_create("a", "t")
    initial = await stores.runs.create("a", "t", run_id="run", max_turns=requested)
    replay = await stores.runs.create("a", "t", run_id="run", max_turns=15)
    assert initial.max_turns == initial.remaining_turns == expected
    assert replay == initial
    start = await RunActivities(context(stores)).start_run(
        StartRunInput("a", "other", "started", requested)
    )
    assert start.max_turns == expected
