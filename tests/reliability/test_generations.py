"""Generation comes from a thread's serialized ownership history."""

import asyncio

from actant.runtime.temporal import generations
from actant.runtime.temporal.activities.runs import RunActivities
from actant.runtime.temporal.types import FinalizeRunInput, StartRunInput
from worker_fixtures import context


async def test_concurrent_open_creates_one_owner_and_redelivers_without_resolution(stores):
    ctx = context(stores)
    runs = RunActivities(ctx)
    candidates = [StartRunInput("a", "t", name, 4) for name in ["one", "two", "three"]]
    results = await asyncio.gather(*(runs.start_run(p) for p in candidates))
    [winner] = [p for p, r in zip(candidates, results, strict=True) if not r.conflict]
    [run] = await stores.runs.list_for_thread("a", "t")
    assert winner.run_id == run.id
    resolver = ctx.resolve_agent
    ctx.resolve_agent = None
    assert await runs.start_run(winner) == results[candidates.index(winner)]
    await runs.finalize_run(FinalizeRunInput("a", "t", winner.run_id, "completed", 0))
    ctx.resolve_agent = resolver
    assert not (await runs.start_run(StartRunInput("a", "t", "next", 2))).conflict
    assert (await runs.start_run(winner)).conflict
    async with stores.thread_transaction("a", "t") as tx:
        original = await generations.generation(tx, run.id)
        current = await generations.current(tx)
        assert original and original.number == 1
        assert current and current.number == 2 and current.run_id == "next"
        assert current.execution_id is None
