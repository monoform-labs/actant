"""Decision and work records have the same commit point as their transcript."""

import asyncio
from dataclasses import replace

import pytest

from actant.runtime.interfaces.receipts import Due, Receipt
from actant.runtime.stores import RuntimeStores


async def test_receipts_are_isolated_and_abort_with_their_transcript(stores: RuntimeStores):
    original = Receipt("job", "x", {"version": 1}, state="pending", position=2, ready_at=10)
    async with stores.thread_transaction("a", "t") as tx:
        await tx.receipts.put(original)
        assert await tx.receipts.get("job", "x") == original
        assert await stores.due_receipts("job", "", before=11, limit=10) == []
    with pytest.raises(asyncio.CancelledError):
        async with stores.thread_transaction("a", "t") as tx:
            record = await tx.receipts.get("job", "x")
            assert record is not None
            record.data["version"] = 2
            await tx.messages.append_user("a", "t", "new")
            await tx.receipts.put(replace(record, state="done", ready_at=None))
            raise asyncio.CancelledError
    assert await stores.messages.list_for_thread("a", "t") == []
    async with stores.thread_transaction("b", "t") as tx:
        assert await tx.receipts.get("job", "x") is None
        await tx.receipts.put(replace(original, ready_at=9))
    async with stores.thread_transaction("a", "t") as tx:
        assert await tx.receipts.get("job", "x") == original
        await tx.receipts.put(replace(original, key="y", position=1, scope="different"))
        await tx.receipts.put(replace(original, key="z", state="done", ready_at=None))
        assert [r.key for r in await tx.receipts.ordered("job", state="pending")] == ["y", "x"]
    assert await stores.due_receipts("job", "", before=8, limit=1) == []
    assert await stores.due_receipts("job", "", before=10, limit=1) == [Due("b", "t", "x")]
    assert await stores.due_receipts("job", "", before=10, limit=3) == [
        Due("b", "t", "x"),
        Due("a", "t", "x"),
    ]


async def test_racing_writers_share_one_sequence(stores: RuntimeStores):
    async def increment() -> int:
        async with stores.thread_transaction("a", "t") as tx:
            row = await tx.receipts.get("head", "input") or Receipt("head", "input", {})
            await asyncio.sleep(0)
            await tx.receipts.put(replace(row, position=row.position + 1))
            return row.position + 1

    assert sorted(await asyncio.gather(*(increment() for _ in range(8)))) == list(range(1, 9))


async def test_application_checkpoint_shares_rollback_and_cannot_replace_owner(stores):
    from actant.runtime import current_run_id, read_checkpoint, write_checkpoint
    from actant.runtime.temporal.types import StartRunInput, FinalizeRunInput
    from actant.runtime.temporal.activities.runs import RunActivities
    from worker_fixtures import context

    activities = RunActivities(context(stores))
    await activities.start_run(StartRunInput("a", "t", "first", 5))
    async with stores.thread_transaction("a", "t") as tx:
        assert await read_checkpoint(tx, "current") is None
        await write_checkpoint(tx, "current", "begun")
        assert await current_run_id(tx) == "first"
    with pytest.raises(asyncio.CancelledError):
        async with stores.thread_transaction("a", "t") as tx:
            await write_checkpoint(tx, "current", "changed")
            raise asyncio.CancelledError
    await activities.finalize_run(FinalizeRunInput("a", "t", "first", "completed", 0))
    async with stores.thread_transaction("a", "t") as tx:
        assert await current_run_id(tx) == "first"
        assert await read_checkpoint(tx, "current") == "begun"


async def test_batch_reads_keep_the_transaction_and_exact_scope(stores: RuntimeStores):
    from actant.runtime.interfaces.receipts import read_many

    keys = [str(i) for i in range(1000)]
    async with stores.thread_transaction("b", "t") as other:
        await other.receipts.put(Receipt("link", "1", {}))
    async with stores.thread_transaction("a", "different") as other:
        await other.receipts.put(Receipt("link", "2", {}))
    async with stores.thread_transaction("a", "t") as tx:
        left = Receipt("link", keys[0], {"owner": 1})
        right = Receipt("link", keys[-1], {"owner": 2})
        for row in [right, left, Receipt("job", "3", {})]:
            await tx.receipts.put(row)
        assert await read_many(tx.receipts, "link", []) == {}
        found = await read_many(tx.receipts, "link", [*keys, keys[0]])
        assert found == {left.key: left, right.key: right}
        found[left.key].data["owner"] = 3
        assert await tx.receipts.get(left.kind, left.key) == left
        with pytest.raises(RuntimeError, match="owning task"):
            await asyncio.create_task(read_many(tx.receipts, "link", keys))
    with pytest.raises(RuntimeError, match="transaction"):
        await read_many(tx.receipts, "link", [])


async def test_batch_reader_supports_stores_with_only_single_reads():
    from unittest.mock import call, create_autospec

    from actant.runtime.interfaces.receipts import ReceiptStore, read_many

    store = create_autospec(ReceiptStore, instance=True)
    saved = Receipt("parent", "two", {"thread_id": "owner"})
    store.get.side_effect = [None, saved]
    rows = await read_many(store, "parent", ["missing", "two", "missing"])
    assert rows == {"two": saved}
    assert store.get.await_args_list == [call("parent", "missing"), call("parent", "two")]
