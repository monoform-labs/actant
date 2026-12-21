"""A duplicate can wait only within the activity's remaining budget."""

import asyncio
from dataclasses import replace
from datetime import UTC, datetime, timedelta

import pytest
from temporalio.testing import ActivityEnvironment
from test_effect_claims import create, claim
from worker_fixtures import context

from actant.runtime import effects
from actant.runtime.temporal.activities.tools import ToolActivities
from actant.tools.base import ToolResult


def worker(limit):
    env = ActivityEnvironment()
    now = datetime.now(UTC)
    short = timedelta(seconds=0.15)
    long = timedelta(seconds=5)
    env.info = replace(
        env.info,
        started_time=now,
        scheduled_time=now,
        start_to_close_timeout=short if limit == "start" else long,
        schedule_to_close_timeout=short if limit == "schedule" else long,
    )
    return env


@pytest.mark.parametrize("case", ["start", "schedule", "missing", "retired", "success", "cancel"])
async def test_duplicate_observer_stops_on_deadline_or_loss(stores, case, monkeypatch):
    record = await create(stores)
    setup = await claim(stores, record)
    assert setup
    invoking = await effects.begin(stores, record, setup)
    assert invoking
    if case == "retired":
        async with stores.thread_transaction("a", "t") as tx:
            await effects.interrupt(tx, record)
    if case == "missing":

        async def removed(self, call):
            raise KeyError(call)

        monkeypatch.setattr(type(stores.tool_calls), "get", removed)
    observer = ToolActivities(context(stores))
    task = asyncio.create_task(worker(case).run(observer._observed, record))
    try:
        if case in ("success", "cancel"):
            await asyncio.sleep(0.04)
            assert not task.done()
            if case == "cancel":
                task.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await task
                return
            await effects.finish(stores, record, invoking, ToolResult.ok("original"))
        # An outer test deadline catches a poll loop that outlives the worker.
        done, _ = await asyncio.wait([task], timeout=1)
        assert task in done
        if case in ("start", "schedule"):
            with pytest.raises(TimeoutError, match="tool"):
                task.result()
        else:
            assert task.result().status == ("completed" if case == "success" else "failed")
        if case != "success":
            async with stores.thread_transaction("a", "t") as tx:
                observed = await effects.lookup(tx, record.id)
                assert observed and observed.token == invoking.token
    finally:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
