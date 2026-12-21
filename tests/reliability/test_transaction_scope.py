"""A transaction's writers expire and may only be used by their owning task."""

import asyncio

import pytest

from actant.runtime.interfaces.receipts import Receipt


@pytest.mark.parametrize("abort", [False, True])
async def test_scope_ends_with_the_transaction(stores, abort):
    async def use():
        async with stores.thread_transaction("a", "t") as tx:
            await tx.messages.append_user("a", "t", "inside")
            await tx.receipts.put(Receipt("test", "first", {}))
            saved.append(tx)
            if abort:
                raise asyncio.CancelledError

    saved = []
    if abort:
        with pytest.raises(asyncio.CancelledError):
            await use()
    else:
        await use()
    [old] = saved
    with pytest.raises(RuntimeError, match="transaction"):
        await old.messages.append_user("a", "t", "escaped")
    with pytest.raises(RuntimeError, match="transaction"):
        await old.receipts.put(Receipt("test", "late", {}))
    with pytest.raises(RuntimeError, match="transaction"):
        await old.tool_calls.get_by_run("r")
    assert [m.content for m in await stores.messages.list_for_thread("a", "t")] == (
        [] if abort else ["inside"]
    )
    async with stores.thread_transaction("a", "t") as fresh:
        assert await fresh.receipts.get("test", "late") is None
        assert bool(await fresh.receipts.get("test", "first")) != abort


async def test_foreign_task_cannot_commit_on_a_borrowed_writer(stores):
    async with stores.thread_transaction("a", "t") as tx:

        async def foreign():
            await tx.messages.append_user("a", "t", "invalid")

        with pytest.raises(RuntimeError, match="transaction"):
            await asyncio.create_task(foreign())
        await tx.messages.append_user("a", "t", "valid")
    assert [m.content for m in await stores.messages.list_for_thread("a", "t")] == ["valid"]


async def test_borrowing_a_connection_or_holding_another_lock_does_not_extend_the_grant(stores):
    from sqlalchemy.ext.asyncio import async_sessionmaker
    from actant.runtime.stores import SQLAlchemyRuntimeStores

    if not isinstance(stores, SQLAlchemyRuntimeStores):
        async with stores.thread_transaction("0", "t") as outer:
            async with stores.thread_transaction("a", "t") as tx:
                await tx.messages.append_user("a", "t", "inside")
            with pytest.raises(RuntimeError, match="transaction"):
                await tx.messages.append_user("a", "t", "after")
            await outer.messages.append_user("0", "t", "valid")
        assert len(await stores.messages.list_for_thread("a", "t")) == 1
        return
    engine = stores.threads.session_factory.kw["bind"]
    async with engine.begin() as connection:
        bound = SQLAlchemyRuntimeStores(
            async_sessionmaker(
                connection, expire_on_commit=False, join_transaction_mode="rollback_only"
            )
        )
        async with bound.thread_transaction("a", "t") as tx:
            await tx.messages.append_user("a", "t", "inside")
        with pytest.raises(RuntimeError, match="transaction"):
            await tx.messages.append_user("a", "t", "after")
        assert connection.in_transaction()
    assert [m.content for m in await stores.messages.list_for_thread("a", "t")] == ["inside"]


async def test_projection_write_error_aborts_all_views_even_when_handled(stores):
    from actant.llm.messages import Message
    from actant.tools.calls import ToolCallRecord

    a, b = ("a", "first"), ("a", "second")
    call = ToolCallRecord("taken", "g", "r", *b, "turn", 1, "task", {})
    await stores.tool_calls.save(call)
    with pytest.raises(RuntimeError, match="transaction"):
        async with stores.thread_transactions([a, b]) as group:
            await group[a].messages.append_user(*a, "rollback")
            with pytest.raises(ValueError, match="already in use"):
                await group[b].messages.append_assistant_with_tool_calls(
                    *b, "turn", Message(role="assistant", content="partial"), [call]
                )
            with pytest.raises(RuntimeError, match="transaction"):
                await group[a].receipts.put(Receipt("test", "late", {}))
    assert not await stores.messages.list_for_thread(*a)
    assert not await stores.messages.list_for_thread(*b)
    async with stores.thread_transaction(*a) as fresh:
        assert await fresh.receipts.get("test", "late") is None


async def test_missing_waiter_is_a_clean_loss_of_the_decision(stores):
    from actant.tools.calls import ToolCallStatus

    async with stores.thread_transaction("a", "t") as tx:
        assert not await tx.tool_calls.finish_waiting("missing", ToolCallStatus.FAILED, result={})
        await tx.messages.append_user("a", "t", "still valid")
    assert len(await stores.messages.list_for_thread("a", "t")) == 1


@pytest.mark.parametrize("failure", ["lookup", "receipt"])
async def test_handled_indirect_write_errors_cannot_commit_a_previous_append(stores, failure):
    from actant.tools.calls import ToolCallStatus

    class FailsSnapshot:
        def __deepcopy__(self, memo):
            raise ValueError("unavailable")

    with pytest.raises(RuntimeError, match="transaction"):
        async with stores.thread_transaction("a", "t") as tx:
            await tx.messages.append_user("a", "t", "uncommitted")
            if failure == "lookup":
                with pytest.raises(KeyError):
                    await tx.tool_calls.update_status("unknown", ToolCallStatus.FAILED)
            else:
                with pytest.raises(ValueError, match="unavailable"):
                    await tx.receipts.put(Receipt("type", "id", {"field": FailsSnapshot()}))
    assert not await stores.messages.list_for_thread("a", "t")
