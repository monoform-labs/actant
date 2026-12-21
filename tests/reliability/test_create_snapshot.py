"""The caller observes the run it created at the insert boundary."""

import asyncio

from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from actant.runtime.stores import SQLAlchemyRuntimeStores
from actant.runtime.types.threads import RunStatus


async def test_first_commit_is_not_replaced_by_a_finalizer_before_create_returns(stores):
    owner = ("a", "t")

    async def create(writer):
        return await writer.runs.create(*owner, run_id="r", max_turns=3)

    async def finish():
        await stores.runs.finish("r", RunStatus.CANCELLED, stop_reason="late")

    if isinstance(stores, SQLAlchemyRuntimeStores):
        committed, resume = asyncio.Event(), asyncio.Event()

        class Paused(AsyncSession):
            async def close(self) -> None:
                await super().close()
                committed.set()
                await resume.wait()

        engine = stores.threads.session_factory.kw["bind"]
        factory = async_sessionmaker[AsyncSession](engine, expire_on_commit=False, class_=Paused)
        async with asyncio.timeout(5):
            creating = asyncio.create_task(create(SQLAlchemyRuntimeStores(factory)))
            try:
                await committed.wait()
                await finish()
            finally:
                resume.set()
                snapshot = await creating
    else:
        snapshot = await create(stores)
        await finish()
    assert snapshot.status == RunStatus.ACTIVE and snapshot.stop_reason is None
    assert (await stores.runs.get("r")).status == RunStatus.CANCELLED
    retried = await stores.runs.create(*owner, run_id="r", max_turns=9)
    assert retried.status == RunStatus.CANCELLED and retried.max_turns == 3
