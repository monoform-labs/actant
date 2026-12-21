"""A restored owner can only describe its own run and ordering slot."""

from dataclasses import replace

import pytest
from worker_fixtures import context

from actant.runtime import resources
from actant.runtime.temporal import generations
from actant.runtime.temporal.activities.runs import RunActivities
from actant.runtime.temporal.types import StartRunInput


@pytest.mark.parametrize("current", [True, False])
@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("number", True),
        ("number", "1"),
        ("number", 1.0),
        ("number", 0),
        ("notify", "0"),
        ("position", 2),
    ],
)
async def test_coerced_owner_cannot_authorize_work(stores, current, field, value):
    await RunActivities(context(stores)).start_run(StartRunInput("a", "t", "r", 5))
    async with stores.thread_transaction("a", "t") as tx:
        row = (
            await tx.receipts.get("owner", "current")
            if current
            else await tx.receipts.get("generation", "r")
        )
        assert row
        damaged = (
            replace(row, position=value)
            if field == "position"
            else replace(row, data={**row.data, field: value})
        )
        await tx.receipts.put(damaged)
        with pytest.raises(ValueError, match="generation"):
            if current:
                await generations.current(tx)
            else:
                await resources.owner_for(tx, "r")
        await tx.receipts.put(row)
        assert await generations.current(tx) == await generations.generation(tx, "r")


async def test_another_run_cannot_be_used_to_close_this_runs_sandbox(stores):
    await RunActivities(context(stores)).start_run(StartRunInput("a", "t", "r", 5))
    async with stores.thread_transaction("a", "t") as tx:
        row = await tx.receipts.get("generation", "r")
        assert row
        await tx.receipts.put(replace(row, key="other"))
        with pytest.raises(ValueError, match="generation"):
            await resources.owner_for(tx, "other")


async def test_legacy_owner_without_a_timer_remains_readable(stores):
    await RunActivities(context(stores)).start_run(StartRunInput("a", "t", "r", 5))
    async with stores.thread_transaction("a", "t") as tx:
        row = await tx.receipts.get("owner", "current")
        assert row
        data = {k: v for k, v in row.data.items() if k not in ("notify", "sandbox", "scope")}
        await tx.receipts.put(replace(row, scope="", data=data))
        head = await generations.current(tx)
        assert head and head.run_id == "r" and not head.notify
