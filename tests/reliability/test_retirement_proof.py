"""Resource proof must join worker cleanup regardless of order or process lifetime."""

from dataclasses import replace

import pytest
from worker_fixtures import context

from actant.runtime import resources, stops, thread_snapshot
from actant.runtime.cancellation import record_cancelled
from actant.runtime.interfaces.receipts import Due
from actant.runtime.temporal.activities.runs import RunActivities
from actant.runtime.temporal.activities.threads import ThreadActivities
from actant.runtime.temporal.types import ApplyThreadCancellationInput, StartRunInput
from test_stop_proof import reserve


@pytest.mark.parametrize("succession", [False, True])
@pytest.mark.parametrize("reach_worker", [False, True])
async def test_provider_retry_after_worker_exit_joins_the_original_stop(
    stores, monkeypatch, succession, reach_worker
):
    ctx = context(stores)
    runs = RunActivities(ctx)
    await runs.start_run(StartRunInput("a", "t", "r", 3))
    await reserve(stores, "stop", "r")
    await record_cancelled(stores, "a", "t", expected_run_id="r")
    async with stores.thread_transaction("a", "t") as tx:
        await stops.acknowledge(tx, "r", descendants=True)
    if reach_worker:

        async def crash(*args, **kwargs):
            raise TimeoutError

        with monkeypatch.context() as m:
            m.setattr(resources, "retire", crash)
            with pytest.raises(TimeoutError):
                await ThreadActivities(ctx).release_resources(
                    ApplyThreadCancellationInput("a", "t", "r"), descendants=True
                )
    if succession:
        await runs.start_run(StartRunInput("a", "t", "new", 3))
    async with stores.thread_transaction("a", "t") as tx:
        before = await thread_snapshot(tx)
        stop = await stops.lookup(tx, "stop")
        assert stop and not stop.terminal
    # Only the independent provider job is retried. No second stop or cancellation activity.
    assert await resources.retire(stores, None, Due("a", "t", "r"))
    async with stores.thread_transaction("a", "t") as tx:
        stop = await stops.lookup(tx, "stop")
        assert stop and stop.terminal is reach_worker
        assert bool(await tx.receipts.get("stop_notice", "stop")) is reach_worker
        if succession:
            assert await thread_snapshot(tx) == before


async def test_another_retirement_scope_cannot_satisfy_a_stop(stores):
    ctx = context(stores)
    await RunActivities(ctx).start_run(StartRunInput("a", "t", "r", 3))
    await reserve(stores, "stop", "r")
    await record_cancelled(stores, "a", "t", expected_run_id="r")
    async with stores.thread_transaction("a", "t") as tx:
        row = await tx.receipts.get("retirement", "r")
        assert row
        await tx.receipts.put(replace(row, scope="other"))
    await ThreadActivities(ctx).release_resources(
        ApplyThreadCancellationInput("a", "t", "r"), descendants=True
    )
    async with stores.thread_transaction("a", "t") as tx:
        stop = await stops.lookup(tx, "stop")
        assert stop and not stop.terminal and not stop.cleanup_complete
        row = await tx.receipts.get("retirement", "r")
        assert row and row.state == "pending"


@pytest.mark.parametrize("evidence", ["closed", "running", "contradiction", "absent"])
@pytest.mark.parametrize("released", [True, False])
async def test_cleanup_probe_after_handoff_is_read_only_and_requires_both_proofs(
    stores, released, evidence
):
    from unittest.mock import AsyncMock, Mock
    from temporalio.client import WorkflowExecutionStatus as Status
    from temporalio.service import RPCError, RPCStatusCode
    from test_stop_commit import active

    runtime, handle = await active(stores)
    stop = await runtime.cancel_thread("a", "t", operation_id="first")
    assert stop.acknowledged and stop.descendants_complete and not stop.cleanup_complete
    await RunActivities(context(stores)).start_run(StartRunInput("a", "t", "new", 2))
    if released:
        assert await resources.retire(stores, None, Due("a", "t", "run"))
    async with stores.thread_transaction("a", "t") as tx:
        before = await thread_snapshot(tx)
        row = await tx.receipts.get("stop", "first")
        assert row
        await tx.receipts.put(replace(row, ready_at=0))
    description = Mock(
        id=stop.workflow_id,
        run_id="exec",
        workflow_type="AgentThreadWorkflow",
        namespace="ns",
        task_queue=runtime.config.task_queue,
        status=Status.RUNNING if evidence == "running" else Status.CANCELED,
        close_time=None if evidence in ("running", "contradiction") else 1,
    )
    handle.describe = AsyncMock(return_value=description)
    if evidence == "absent":
        handle.describe.side_effect = RPCError("gone", RPCStatusCode.NOT_FOUND, b"")
    assert await runtime.reconcile_pending() == 1
    handle.describe.assert_awaited_once()
    handle.cancel.assert_awaited_once()
    handle.execute_update.assert_awaited_once()
    async with stores.thread_transaction("a", "t") as tx:
        assert before == await thread_snapshot(tx)
        result = await stops.lookup(tx, "first")
        assert (
            result
            and result.acknowledged
            and result.terminal == (released and evidence == "closed")
        )
        if evidence in ("contradiction", "absent"):
            assert result.state == stops.CancellationState.UNRESOLVED
        if not result.terminal:
            row = await tx.receipts.get("stop", "first")
            assert row and row.ready_at and row.ready_at > 0
    if not released:
        assert await resources.retire(stores, None, Due("a", "t", "run"))
    if evidence != "closed":
        description.status, description.close_time = Status.TERMINATED, 1
        handle.describe.side_effect = None
        async with stores.thread_transaction("a", "t") as tx:
            row = await tx.receipts.get("stop", "first")
            assert row
            await tx.receipts.put(replace(row, ready_at=0))
        assert await runtime.reconcile_pending() == 1
    async with stores.thread_transaction("a", "t") as tx:
        final = await stops.lookup(tx, "first")
        assert final and final.state == stops.CancellationState.CONFIRMED
        assert before == await thread_snapshot(tx)
    handle.cancel.assert_awaited_once()
