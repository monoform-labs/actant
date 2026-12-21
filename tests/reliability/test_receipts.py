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
