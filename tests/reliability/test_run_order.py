"""Positions preserve acquisition order even across clock skew and retention."""

from datetime import UTC, datetime, timedelta

from sqlalchemy import update

from actant.runtime.stores import SQLAlchemyRuntimeStores
from actant.runtime.stores.postgres.models import ActantRunModel
from test_retention import prune


async def test_latest_and_history_use_the_same_acquisition_order(stores):
    sql = isinstance(stores, SQLAlchemyRuntimeStores)
    m = ActantRunModel

    async def create(run_id):
        return await stores.runs.create("a", "t", run_id=run_id, max_turns=4)

    async def stamp(run_id, days):
        if sql:
            async with stores.runs.session_factory.begin() as session:
                await session.execute(
                    update(m)
                    .where(m.run_id == run_id)
                    .values(created_at=datetime(2030, 1, 1, tzinfo=UTC) + timedelta(days=days))
                )

    async def check(*expected):
        assert await stores.runs.latest_id("a", "t") == expected[0]
        assert [r.id for r in await stores.runs.list_for_thread("a", "t")] == list(expected)

    await create("z")
    await stamp("z", 100)
    await create("b")
    await stamp("b", 3)
    await create("a")
    await stamp("a", 3)
    await create("b")
    await check("a", "b", "z")
    await prune(stores, "a")
    await check("b", "z")
    await create("new")
    await check("new", "b", "z")


async def test_legacy_run_stays_before_new_runs_and_aborted_insert_is_absent(stores):
    import asyncio
    import pytest

    await stores.runs.create("a", "t", run_id="legacy", max_turns=4)
    if isinstance(stores, SQLAlchemyRuntimeStores):
        async with stores.runs.session_factory.begin() as session:
            await session.execute(
                update(ActantRunModel).values(
                    position=None, created_at=datetime(2100, 1, 1, tzinfo=UTC)
                )
            )
    async with stores.thread_transaction("a", "t") as tx:
        await tx.runs.create("a", "t", run_id="current", max_turns=4)
        assert await tx.runs.latest_id("a", "t") == "current"
    with pytest.raises(asyncio.CancelledError):
        async with stores.thread_transaction("a", "t") as tx:
            await tx.runs.create("a", "t", run_id="aborted", max_turns=4)
            raise asyncio.CancelledError
    assert [r.id for r in await stores.runs.list_for_thread("a", "t")] == ["current", "legacy"]
