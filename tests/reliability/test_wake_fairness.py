"""A due scan of one must make progress past an undeliverable row."""

from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

from actant.runtime import AgentRuntime
from actant.runtime.interfaces.receipts import Receipt


def runtime(stores):
    client = Mock(namespace="local")
    client.start_workflow = AsyncMock(return_value=SimpleNamespace(result_run_id="started"))
    return AgentRuntime(client=client, stores=stores), client


async def test_blocked_successor_cannot_starve_its_own_spawn(stores):
    rt, client = runtime(stores)
    async with stores.thread_transaction("a", "child") as tx:
        first = await rt.admit_message(tx, "brief")
        await tx.receipts.put(Receipt("spawn", "first", {"request_id": first.request_id}))
        second = await rt.admit_message(tx, "follow-up")
        # The first worker sent and crashed before saving a reply. Its lease
        # expired later than the due date of the unattempted follow-up.
        for item, ready in [(first, 2), (second, 1)]:
            row = await tx.receipts.get("inbox", item.request_id)
            assert row
            await tx.receipts.put(replace(row, ready_at=ready))
    assert await rt.reconcile_pending(limit=1) == 0
    client.start_workflow.assert_not_called()
    assert await rt.reconcile_pending(limit=1) == 1
    [brief] = client.start_workflow.await_args.args[1].carry_inbox
    assert brief.request_id == first.request_id
    assert (await rt.dispatch_message(second)).execution_id == "started"
    assert client.start_workflow.await_count == 2


async def test_unreadable_payload_stays_recoverable_and_cannot_block_another_thread(
    stores, caplog
):
    rt, client = runtime(stores)
    broken = Receipt(
        "inbox",
        "bad",
        {"message": "private-body"},
        "accepted",
        position=1,
        scope=rt._scope,
        ready_at=0,
    )
    async with stores.thread_transaction("a", "first") as tx:
        await tx.receipts.put(broken)
    async with stores.thread_transaction("a", "second") as tx:
        await rt.admit_message(tx, "eligible")
    assert await rt.reconcile_pending(limit=1) == 0
    assert await rt.reconcile_pending(limit=1) == 1
    assert client.start_workflow.await_args.args[1].thread_id == "second"
    async with stores.thread_transaction("a", "first") as tx:
        kept = await tx.receipts.get("inbox", "bad")
        assert kept and kept.ready_at and kept.ready_at > 0
        assert replace(kept, ready_at=0) == broken
    assert "private-body" not in caplog.text


async def test_failure_backoff_cannot_resurrect_reassigned_or_settled_work(stores):
    from actant.runtime.interfaces.receipts import Due
    from actant.runtime.recovery import defer_failure

    rt, _ = runtime(stores)
    original = Receipt("inbox", "key", {"version": 1}, "accepted", scope=rt._scope, ready_at=1)
    for saved in (
        replace(original, ready_at=100, data={"sending": "changed"}),
        replace(original, ready_at=None, state="cancelled"),
        replace(original, scope="new"),
    ):
        async with stores.thread_transaction("a", "t") as tx:
            await tx.receipts.put(saved)
        await defer_failure(
            stores,
            "inbox",
            Due("a", "t", "key"),
            TimeoutError(),
            scope=rt._scope,
            due_by=10,
            delay=20,
        )
        async with stores.thread_transaction("a", "t") as tx:
            assert await tx.receipts.get("inbox", "key") == saved
