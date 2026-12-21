"""Nested projections must fail before attempting a second write lock."""

import asyncio

import pytest


@pytest.mark.parametrize("operation", ["reenter", "direct", "reverse", "group"])
async def test_same_task_cannot_wait_for_its_own_writer(stores, operation):
    high, low = ("b", "t"), ("a", "t")
    async with stores.thread_transaction(*high) as outer:
        await outer.messages.append_user(*high, "before")
        async with asyncio.timeout(1):
            with pytest.raises(RuntimeError, match="thread_transactions"):
                if operation == "direct":
                    await stores.messages.append_user(*high, "direct")
                elif operation == "group":
                    async with stores.thread_transactions([high, ("c", "t")]):
                        pytest.fail("unexpected inner group")
                else:
                    key = high if operation == "reenter" else low
                    async with stores.thread_transaction(*key):
                        pytest.fail("unexpected inner transaction")
        await outer.messages.append_user(*high, "after")
    assert [m.content for m in await stores.messages.list_for_thread(*high)] == ["before", "after"]
    async with stores.thread_transactions([high, low]) as group:
        await group[low].messages.append_user(*low, "valid")
    assert [m.content for m in await stores.messages.list_for_thread(*low)] == ["valid"]


async def test_independent_keys_in_one_task_respect_the_driver(stores):
    from actant.runtime.stores import SQLAlchemyRuntimeStores

    single_writer = (
        isinstance(stores, SQLAlchemyRuntimeStores)
        and stores.threads.session_factory.kw["bind"].dialect.name == "sqlite"
    )

    async def independent():
        async with stores.thread_transaction("b", "t") as tx:
            await tx.messages.append_user("b", "t", "nested")

    async with asyncio.timeout(3):
        async with stores.thread_transaction("a", "t") as tx:
            await tx.messages.append_user("a", "t", "outer")
            if single_writer:
                with pytest.raises(RuntimeError, match="thread_transactions"):
                    await independent()
            else:
                await independent()
    assert len(await stores.messages.list_for_thread("b", "t")) == int(not single_writer)
