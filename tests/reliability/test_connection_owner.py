"""Two sessions bound to one connection cannot be independent transactions."""

import asyncio

import pytest
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine
from sqlalchemy.pool import StaticPool

from actant.runtime.stores import SQLAlchemyRuntimeStores


async def _overlap(first, other, operation, foreign, *, shared):
    async with first.thread_transaction("a", "one") as tx:
        await tx.messages.append_user("a", "one", "private")

        async def interfere():
            if operation == "read":
                return await other.messages.list_for_thread("a", "one")
            if operation == "scan":
                return await other.due_receipts("k", "s", before=3, limit=2)
            if operation == "sandbox":
                return await other.sandboxes.get("box")
            if operation == "direct":
                return await other.messages.append_user("b", "two", "stray")
            async with other.thread_transaction("b", "two") as inner:
                await inner.messages.append_user("b", "two", "lost")

        async with asyncio.timeout(4):
            if shared:
                with pytest.raises(RuntimeError, match="connection"):
                    if foreign:
                        await asyncio.create_task(interfere())
                    else:
                        await interfere()
            else:
                result = await asyncio.create_task(interfere()) if foreign else await interfere()
                if operation in ("read", "scan", "sandbox"):
                    assert not result

        assert [m.content for m in await tx.messages.list_for_thread("a", "one")] == ["private"]
        await tx.messages.append_user("a", "one", "complete")
    assert len(await other.messages.list_for_thread("b", "two")) == int(
        not shared and operation in ("direct", "transaction")
    )
    assert [m.content for m in await other.messages.list_for_thread("a", "one")] == [
        "private",
        "complete",
    ]


@pytest.mark.parametrize("foreign", [False, True])
@pytest.mark.parametrize("operation", ["read", "scan", "sandbox", "direct", "transaction"])
async def test_two_sessions_cannot_share_a_checked_out_connection(stores, operation, foreign):
    if not isinstance(stores, SQLAlchemyRuntimeStores):
        await _overlap(stores, stores, operation, foreign, shared=False)
        return
    engine = stores.threads.session_factory.kw["bind"]
    async with engine.begin() as connection:

        def bound():
            return SQLAlchemyRuntimeStores(
                async_sessionmaker(
                    connection, expire_on_commit=False, join_transaction_mode="rollback_only"
                )
            )

        await _overlap(bound(), bound(), operation, foreign, shared=True)
        assert connection.in_transaction()
    assert len(await stores.messages.list_for_thread("a", "one")) == 2


@pytest.mark.parametrize("operation", ["read", "scan", "sandbox", "direct", "transaction"])
async def test_only_a_static_pool_must_reject_a_different_task(stores, operation):
    if not isinstance(stores, SQLAlchemyRuntimeStores):
        await _overlap(stores, stores, operation, False, shared=False)
        return
    engine = stores.threads.session_factory.kw["bind"]
    if engine.dialect.name != "sqlite":
        await _overlap(stores, stores, operation, True, shared=False)
        return
    made = create_async_engine(engine.url, poolclass=StaticPool)
    try:

        def pooled():
            return SQLAlchemyRuntimeStores(async_sessionmaker(made, expire_on_commit=False))

        await _overlap(pooled(), pooled(), operation, True, shared=True)
    finally:
        await made.dispose()


async def test_cancellation_while_closing_cannot_release_the_connection(stores):
    if not isinstance(stores, SQLAlchemyRuntimeStores):
        async with stores.thread_transaction("a", "one") as tx:
            await tx.messages.append_user("a", "one", "saved")
        assert len(await stores.messages.list_for_thread("a", "one")) == 1
        return
    closing, release = asyncio.Event(), asyncio.Event()

    class PausedSession(AsyncSession):
        async def close(self) -> None:
            closing.set()
            await release.wait()
            await super().close()

    engine = stores.threads.session_factory.kw["bind"]
    async with asyncio.timeout(5), engine.begin() as connection:
        other = SQLAlchemyRuntimeStores(async_sessionmaker(connection, expire_on_commit=False))
        factory = async_sessionmaker[AsyncSession](
            connection, class_=PausedSession, expire_on_commit=False
        )
        paused = SQLAlchemyRuntimeStores(factory)
        task = asyncio.create_task(paused.messages.append_user("a", "one", "saved"))
        try:
            await closing.wait()
            for _ in range(2):
                task.cancel()
                await asyncio.sleep(0)
                with pytest.raises(RuntimeError, match="connection"):
                    await other.messages.list_for_thread("a", "one")
        finally:
            release.set()
            with pytest.raises(asyncio.CancelledError):
                await task
        assert [m.content for m in await other.messages.list_for_thread("a", "one")] == ["saved"]
