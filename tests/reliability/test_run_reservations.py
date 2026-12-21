"""Different thread locks cannot both publish the same run ID."""

import asyncio

import pytest
from worker_fixtures import context

from actant.runtime.stores import InMemoryRuntimeStores
from actant.runtime.temporal.activities.runs import RunActivities
from actant.runtime.temporal.types import StartRunInput


@pytest.mark.parametrize("abort", [False, True])
async def test_in_flight_run_is_private_until_commit_or_abort(abort):
    stores = InMemoryRuntimeStores()
    acts = RunActivities(context(stores))
    payload = StartRunInput("a", "other", "shared", 5)

    async def original():
        async with stores.thread_transaction("a", "first") as tx:
            created = await tx.runs.create("a", "first", run_id="shared", max_turns=3)
            assert await tx.runs.create("a", "first", run_id="shared", max_turns=7) == created
            with pytest.raises(KeyError):
                await stores.runs.get("shared")
            assert (await acts.start_run(payload)).conflict
            with pytest.raises(RuntimeError, match="reserved"):
                await stores.runs.create("a", "other", run_id="shared", max_turns=9)
            assert not await stores.runs.list_for_thread("a", "other")
            if abort:
                raise asyncio.CancelledError

    if abort:
        with pytest.raises(asyncio.CancelledError):
            await original()
    else:
        await original()
    assert (await acts.start_run(payload)).conflict != abort
    record = await stores.runs.get("shared")
    other = await stores.threads.get("a", "other")
    assert (record.thread_id, record.max_turns, other.active_run_id) == (
        ("other", 5, "shared") if abort else ("first", 3, None)
    )


async def test_committed_run_keeps_the_first_owner(stores):
    acts = RunActivities(context(stores))
    ids = ("left", "right")
    attempts = await asyncio.gather(
        *(acts.start_run(StartRunInput("a", name, "shared", 4)) for name in ids)
    )
    [owner] = [name for name, result in zip(ids, attempts, strict=True) if not result.conflict]
    assert (await stores.runs.get("shared")).thread_id == owner
    for name in ids:
        row = await stores.threads.get("a", name)
        assert row.active_run_id == ("shared" if name == owner else None)
