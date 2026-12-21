"""Any permanently unreadable first item must yield a bounded queue to its peers."""

from dataclasses import replace
from unittest.mock import AsyncMock, Mock

import pytest

from actant.runtime import AgentRuntime, stops
from actant.runtime.interfaces.receipts import Due, Receipt


@pytest.mark.parametrize(
    "kind,state",
    [
        ("completion", "recorded"),
        ("retirement", "pending"),
        ("stop", "unresolved"),
        (stops.CANCELLATION_NOTICE, "pending"),
        ("owner", "active"),
        ("inbox", "accepted"),
    ],
)
async def test_no_progress_defers_only_the_unchanged_due_item(stores, kind, state, caplog):
    hook = AsyncMock()
    runtime = AgentRuntime(
        client=Mock(namespace="local"),
        stores=stores,
        cancellation_handler=hook,
        run_completion_handler=hook,
    )
    first = Receipt(
        kind, "private-key", {"invalid": "private-data"}, state, scope=runtime._scope, ready_at=0
    )
    second = replace(first, key="other", ready_at=1)
    for thread, receipt in (("x", first), ("y", second)):
        async with stores.thread_transaction("a", thread) as tx:
            await tx.threads.get_or_create("a", thread)
            await tx.receipts.put(receipt)

    assert await runtime.reconcile_pending(limit=1) == 0
    assert await stores.due_receipts(kind, runtime._scope, before=10, limit=1) == [
        Due("a", "y", "other")
    ]
    async with stores.thread_transaction("a", "x") as tx:
        row = await tx.receipts.get(kind, first.key)
        assert row and row.ready_at and row.ready_at > 10 and replace(row, ready_at=0) == first
    hook.assert_not_awaited()
    assert "private-data" not in caplog.text and "private-key" not in caplog.text


async def test_a_failed_handler_cannot_leak_its_event_in_recovery_logs(stores, caplog):
    failed = AsyncMock(side_effect=RuntimeError("private callback payload"))
    runtime = AgentRuntime(
        client=Mock(namespace="local"), stores=stores, cancellation_handler=failed
    )
    async with stores.thread_transaction("a", "t") as tx:
        await runtime.admit_message(tx, "one")
    await runtime.cancel_thread("a", "t", operation_id="stop")
    assert await runtime.reconcile_pending() == 0
    failed.assert_awaited_once()
    assert "private callback payload" not in caplog.text
    async with stores.thread_transaction("a", "t") as tx:
        row = await tx.receipts.get(stops.CANCELLATION_NOTICE, "stop")
        assert row and row.state == "pending" and row.ready_at


@pytest.mark.parametrize("limit", [True, -1, 1.1])
async def test_bound_is_a_nonnegative_integer_on_every_store(stores, limit):
    runtime = AgentRuntime(client=Mock(namespace="local"), stores=stores)
    with pytest.raises(ValueError):
        await runtime.reconcile_pending(limit=limit)
    assert await runtime.reconcile_pending(limit=0) == 0
