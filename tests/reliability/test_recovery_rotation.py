"""An advisory page full of one thread must leave room for a healthy peer."""

import asyncio
import logging
from dataclasses import replace
from time import perf_counter, time
from uuid import uuid4

import pytest
from runtime_fixtures import postgres_stores
from sql_work import measure

from actant.runtime import recovery
from actant.runtime.interfaces.receipts import Receipt


async def seed(stores, agent, count, ready):
    async with stores.thread_transaction(agent, "same") as tx:
        for n in range(count):
            await tx.receipts.put(
                Receipt("inbox", f"private-{n:03}", {}, scope="q", ready_at=ready + n)
            )


async def test_a_full_page_cannot_hide_another_agent_behind_a_blocked_callback(stores, caplog):
    await seed(stores, "slow", 32, 1)
    await seed(stores, "fast", 1, 40)
    blocked, released, progress = (asyncio.Event() for _ in range(3))
    calls = []
    start = perf_counter()

    async def deliver(item, before):
        calls.append(item)
        if item.agent_id == "slow":
            blocked.set()
            await released.wait()
            raise TimeoutError("private response")
        await blocked.wait()
        progress.set()
        return True

    with caplog.at_level(logging.DEBUG, logger=recovery.__name__):
        sweep = asyncio.create_task(recovery.sweep(stores, "inbox", "q", 8, deliver, timeout=10))
        try:
            await asyncio.wait_for(progress.wait(), 3)
            print(f"healthy_ms={(perf_counter() - start) * 1000:.2f}")
            assert not sweep.done()
        finally:
            released.set()
            assert await sweep == 1
    assert [item.agent_id for item in calls] == ["slow", "fast"]
    assert "attempted=2 delivered=1" in caplog.text
    assert "oldest_due_s" in caplog.text
    assert "private-" not in caplog.text and "private response" not in caplog.text
    async with stores.thread_transaction("slow", "same") as tx:
        rows = await tx.receipts.ordered("inbox")
        assert rows[0].ready_at > 32 and rows[1].ready_at == 2


async def test_rotation_preserves_thread_order_and_bounds_total_attempts(stores):
    for agent, ready in (("a", 1), ("b", 2), ("c", 3)):
        await seed(stores, agent, 6, ready)
    active = set()
    seen = []
    high = 0

    async def deliver(item, before):
        nonlocal high
        agent = item.agent_id
        assert agent not in active
        active.add(agent)
        high = max(high, len(active))
        await asyncio.sleep(0)
        seen.append((agent, item.key))
        active.remove(agent)
        return True

    assert await recovery.sweep(stores, "inbox", "q", 6, deliver, timeout=5) == 6
    assert high == 2
    assert {a for a, _ in seen[:3]} == {"a", "b", "c"}
    for agent in ("a", "b", "c"):
        keys = [key for a, key in seen if a == agent]
        assert keys == sorted(set(keys))


async def test_cancelling_a_scan_joins_both_active_deliveries(stores):
    for agent in ("a", "b", "c"):
        await seed(stores, agent, 1, 1)
    started, done = set(), set()
    ready = asyncio.Event()

    async def deliver(item, before):
        started.add(item.agent_id)
        if len(started) == 2:
            ready.set()
        try:
            await asyncio.Event().wait()
        finally:
            done.add(item.agent_id)
        return True

    scan = asyncio.create_task(recovery.sweep(stores, "inbox", "q", 3, deliver, timeout=10))
    try:
        await asyncio.wait_for(ready.wait(), 3)
    finally:
        scan.cancel()
        with pytest.raises(asyncio.CancelledError):
            await scan
    assert started == done == {"a", "b"}


async def test_an_old_failure_cannot_move_a_rescheduled_item_even_if_still_due(stores):
    await seed(stores, "a", 1, 1)
    [item] = await stores.due_receipts("inbox", "q", before=10, limit=1)
    async with stores.thread_transaction("a", "same") as tx:
        row = await tx.receipts.get("inbox", item.key)
        assert row
        newer = replace(row, ready_at=5, data={"lease": "new"})
        await tx.receipts.put(newer)
    await recovery.defer_failure(stores, "inbox", item, None, scope="q", due_by=10, delay=30)
    async with stores.thread_transaction("a", "same") as tx:
        assert await tx.receipts.get("inbox", item.key) == newer


async def test_empty_scan_uses_one_query_and_reports_zero_attempts(caplog):
    async with postgres_stores("scan_" + uuid4().hex) as stores:
        await seed(stores, "later", 1, time() + 60)

        async def deliver(item, before):
            pytest.fail("nothing due")

        with caplog.at_level(logging.DEBUG, logger=recovery.__name__), measure(stores) as empty:
            assert not await recovery.sweep(stores, "inbox", "q", 8, deliver, timeout=10)
        assert empty.statements == 1
        assert "threads=0 attempted=0 delivered=0 oldest_due_s=0.000" in caplog.text
