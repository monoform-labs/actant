"""Link publication must be atomic even when two writers name opposite parents."""

import asyncio

import pytest

from actant.runtime.interfaces.receipts import Receipt


async def test_group_commit_abort_and_reverse_order(stores):
    first, second = ("a", "shared"), ("b", "shared")

    async def both(keys, abort=False):
        async with stores.thread_transactions(keys) as locked:
            assert locked[first].group is locked[second].group
            previous = []
            for key in (first, second):
                tx = locked[key]
                thread = await tx.threads.get(*key)
                previous.append(thread.turn_count)
                thread.turn_count += 1
                await tx.threads.update(thread)
                await tx.receipts.put(Receipt("edge", "1", {}, position=thread.turn_count))
                await asyncio.sleep(0)
            if abort:
                raise asyncio.CancelledError
        return previous

    with pytest.raises(asyncio.CancelledError):
        await both([first, second], abort=True)
    assert not await stores.threads.list_named("shared")
    attempts = await asyncio.wait_for(
        asyncio.gather(both([first, second, first]), both([second, first])), 5
    )
    assert sorted(attempts) == [[0, 0], [1, 1]]
    with pytest.raises(asyncio.CancelledError):
        await both([second, first], abort=True)
    threads = await stores.threads.list_named("shared")
    assert {t.agent_id for t in threads} == {"a", "b"}
    for thread in threads:
        async with stores.thread_transaction(thread.agent_id, thread.id) as tx:
            row = await tx.receipts.get("edge", "1")
            assert row and row.position == thread.turn_count == 2
