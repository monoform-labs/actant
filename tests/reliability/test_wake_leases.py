"""Advisory scans can overlap and network responses can arrive after ownership changes."""

import asyncio
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
from worker_fixtures import wait

from actant.runtime import AgentRuntime


def server(start):
    return Mock(namespace="test", start_workflow=AsyncMock(side_effect=start))


async def test_concurrent_scans_only_count_the_actual_delivery(stores, monkeypatch):
    client = server([SimpleNamespace(result_run_id="ack")])
    rt = AgentRuntime(client=client, stores=stores)
    async with stores.thread_transaction("a", "t") as tx:
        await rt.admit_message(tx, "one", key="same")
    scan = stores.due_receipts
    waiting = asyncio.Event()
    selected = []

    async def both(kind, *args, **kwargs):
        result = await scan(kind, *args, **kwargs)
        if kind == "inbox":
            selected.append(result)
            if len(selected) == 2:
                waiting.set()
            await wait(waiting)
        return result

    monkeypatch.setattr(stores, "due_receipts", both)
    counts = await asyncio.gather(rt.reconcile_pending(), rt.reconcile_pending())
    assert selected[0] == selected[1] and len(selected[0]) == 1
    assert client.start_workflow.await_count == 1
    assert sorted(counts) == [0, 1]


@pytest.mark.parametrize("lose", [True, False])
async def test_replaced_lease_owns_the_final_acknowledgement(stores, lose):
    sent, release = asyncio.Event(), asyncio.Event()

    async def start(*args, **kwargs):
        if not sent.is_set():
            sent.set()
            await wait(release)
            if lose:
                raise TimeoutError
            return SimpleNamespace(result_run_id="stale")
        return SimpleNamespace(result_run_id="winner")

    client = server(start)
    runtime = AgentRuntime(client=client, stores=stores)
    async with stores.thread_transaction("a", "t") as tx:
        target = await runtime.admit_message(tx, "first", key="one")

    first = asyncio.create_task(runtime.dispatch_message(target))
    try:
        await wait(sent)
        async with stores.thread_transaction("a", "t") as tx:
            row = await tx.receipts.get("inbox", target.request_id)
            assert row and row.data.get("sending")
            await tx.receipts.put(replace(row, ready_at=0))
        assert await runtime.reconcile_pending(limit=1) == 1
    finally:
        release.set()
        observed = await first
    durable = await runtime.message_receipt("a", "t", key="one")
    assert observed == durable and observed.execution_id == "winner"
    assert client.start_workflow.await_count == 2
