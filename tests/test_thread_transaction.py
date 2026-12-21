"""A thread's writers serialize even when they live on different workers."""

import asyncio
from uuid import uuid4

import pytest
from runtime_fixtures import postgres_stores
from sqlalchemy.ext.asyncio import async_sessionmaker

from actant.runtime.stores import RuntimeStores, SQLAlchemyRuntimeStores
from actant.tools.calls import ToolCallRecord, ToolCallStatus


async def test_waiting_writer_observes_the_whole_commit(runtime_stores: RuntimeStores) -> None:
    stores = runtime_stores
    started = asyncio.Event()

    async def competing_writer() -> list[object]:
        started.set()
        async with stores.thread_transaction("a", "t") as tx:
            return [m.content for m in await tx.messages.list_for_thread("a", "t")]

    async with stores.thread_transaction("a", "t") as tx:
        await tx.messages.append_user("a", "t", "first")
        waiter = asyncio.create_task(competing_writer())
        await asyncio.wait_for(started.wait(), 5)
        # Unrelated threads, including the same thread ID on another agent, can proceed.
        async with asyncio.timeout(5):
            async with stores.thread_transaction("b", "t") as other:
                await other.messages.append_user("b", "t", "independent")
        assert not waiter.done()
        assert not await stores.messages.list_for_thread("a", "t")
        await tx.messages.append_user("a", "t", "second")

    assert await asyncio.wait_for(waiter, 5) == ["first", "second"]
    assert [m.content for m in await stores.messages.list_for_thread("b", "t")] == ["independent"]


async def test_aborted_transaction_cannot_mutate_existing_rows(runtime_stores: RuntimeStores):
    stores = runtime_stores
    await stores.messages.append_user("a", "t", "before")
    await stores.tool_calls.save(
        ToolCallRecord("c", "g", "r", "a", "t", "turn", 1, "act", {"n": 1})
    )
    with pytest.raises(asyncio.CancelledError):
        async with stores.thread_transaction("a", "t") as tx:
            call = await tx.tool_calls.get("c")
            call.status = ToolCallStatus.FAILED
            call.args["n"] = 2
            (await tx.messages.list_for_thread("a", "t"))[0].content = "changed"
            await tx.tool_calls.update_status("c", ToolCallStatus.RUNNING)
            await tx.messages.append_user("a", "t", "uncommitted")
            raise asyncio.CancelledError

    original = await stores.tool_calls.get("c")
    assert (original.status, original.args) == (ToolCallStatus.REQUESTED, {"n": 1})
    assert [m.content for m in await stores.messages.list_for_thread("a", "t")] == ["before"]


@pytest.mark.parametrize("result", [True, False])
async def test_direct_append_waits_for_transaction(runtime_stores: RuntimeStores, result: bool):
    stores = runtime_stores
    started = asyncio.Event()

    async def append():
        started.set()
        if result:
            return await stores.messages.append_tool_result("a", "t", "turn", "c", "act", {})
        return await stores.messages.append_user("a", "t", "new")

    async with stores.thread_transaction("a", "t") as tx:
        await tx.messages.append_user("a", "t", "one")
        pending = asyncio.create_task(append())
        await asyncio.wait_for(started.wait(), 5)
        await tx.messages.append_user("a", "t", "two")
        assert not pending.done()

    appended = await asyncio.wait_for(pending, 5)
    first, second, third = await stores.messages.list_for_thread("a", "t")
    assert (first.content, second.content, third.id) == ("one", "two", appended.id)


async def test_preexisting_postgres_snapshot_cannot_silently_bypass_serialization():
    async with postgres_stores("isolation_" + uuid4().hex) as stores:
        await stores.threads.get_or_create("a", "t")
        engine = stores.threads.session_factory.kw["bind"].execution_options(
            isolation_level="REPEATABLE READ"
        )
        async with engine.begin() as connection:
            bound = SQLAlchemyRuntimeStores(
                async_sessionmaker(
                    connection, expire_on_commit=False, join_transaction_mode="rollback_only"
                )
            )
            with pytest.raises(ValueError, match="READ COMMITTED"):
                async with bound.thread_transaction("a", "t"):
                    pytest.fail("stale snapshot was accepted")
        assert not await stores.messages.list_for_thread("a", "t")


@pytest.mark.parametrize("bound", [False, True])
@pytest.mark.parametrize("direct", [False, True])
async def test_driver_autocommit_is_rejected_before_any_write(bound: bool, direct: bool):
    async with postgres_stores("autocommit_" + uuid4().hex) as stores:
        engine = stores.threads.session_factory.kw["bind"].execution_options(
            isolation_level="AUTOCOMMIT"
        )
        async with engine.begin() as connection:
            unsafe = SQLAlchemyRuntimeStores(
                async_sessionmaker(connection if bound else engine, expire_on_commit=False)
            )
            with pytest.raises(ValueError, match="AUTOCOMMIT"):
                if direct:
                    await unsafe.messages.append_user("a", "missing", "orphan")
                else:
                    async with unsafe.thread_transaction("a", "missing"):
                        pytest.fail("an atomic projection cannot use an autocommitting driver")
        with pytest.raises(KeyError):
            await stores.threads.get("a", "missing")
        assert not await stores.messages.list_for_thread("a", "missing")
