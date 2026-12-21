"""The server response must commit against the exact reserved owner, in one transaction."""

from dataclasses import replace
from unittest.mock import AsyncMock, Mock

import pytest
from temporalio.testing import ActivityEnvironment
from worker_fixtures import context

from actant.runtime import AgentRuntime, CancellationState, stops
from actant.runtime.temporal.activities.runs import RunActivities
from actant.runtime.temporal.types import StartRunInput
from actant.runtime.types.threads import ThreadStatus, RunStatus


async def active(stores):
    client = Mock(namespace="ns")
    runtime = AgentRuntime(client=client, stores=stores)
    env = ActivityEnvironment()
    env.info = replace(
        env.info,
        workflow_id=runtime._workflow_id("a", "t"),
        workflow_run_id="exec",
        namespace="ns",
        task_queue=runtime.config.task_queue,
    )
    await env.run(RunActivities(context(stores)).start_run, StartRunInput("a", "t", "run", 4))
    handle = client.get_workflow_handle.return_value
    handle.execute_update = AsyncMock(return_value=True)
    handle.cancel = AsyncMock()
    return runtime, handle


@pytest.mark.parametrize(
    "changed",
    ["generation", "execution", "route", "identity", "scope", "run", "pointer", "control"],
)
async def test_mismatched_evidence_during_delivery_cannot_close_the_run(stores, changed):
    runtime, handle = await active(stores)

    async def delayed():
        async with stores.thread_transaction("a", "t") as tx:
            if changed == "control":
                return
            if changed == "run":
                await tx.runs.finish("run", RunStatus.IDLE)
                return
            if changed == "pointer":
                thread = await tx.threads.get("a", "t")
                thread.status = ThreadStatus.FAILED
                await tx.threads.update(thread)
                return
            change = {
                "generation": {"number": 2},
                "execution": {"execution_id": "other"},
                "route": {"workflow_id": "other"},
                "scope": {"scope": "other"},
                "identity": {"number": 3},
            }[changed]
            for kind, key in [("generation", "run"), ("owner", "current")]:
                row = await tx.receipts.get(kind, key)
                assert row
                await tx.receipts.put(replace(row, data={**row.data, **change}))
                if changed == "identity":
                    break

    handle.cancel.side_effect = delayed
    result = await runtime.cancel_thread("a", "t", operation_id="test")
    handle.cancel.assert_awaited_once()
    if changed == "control":
        assert result.acknowledged
        assert (await stores.threads.get("a", "t")).status == ThreadStatus.CANCELLED
        return
    assert result.state == CancellationState.UNRESOLVED and not result.acknowledged
    assert (await stores.threads.get("a", "t")).active_run_id == "run"
    assert (await stores.runs.get("run")).status == (
        RunStatus.IDLE if changed == "run" else RunStatus.ACTIVE
    )
    async with stores.thread_transaction("a", "t") as tx:
        assert not await tx.receipts.get("completion", "run")


async def test_projection_and_accepted_stop_roll_back_together(stores, monkeypatch):
    runtime, handle = await active(stores)
    monkeypatch.setattr(stops, "advance", AsyncMock(side_effect=OSError("record failure")))
    with pytest.raises(OSError, match="record failure"):
        await runtime.cancel_thread("a", "t", operation_id="test")
    handle.cancel.assert_awaited_once()
    target = await runtime.cancellation_receipt("a", "t", "test")
    assert target and target.state == CancellationState.REQUESTED
    assert (await stores.threads.get("a", "t")).active_run_id == "run"
    assert (await stores.runs.get("run")).status == RunStatus.ACTIVE
    async with stores.thread_transaction("a", "t") as tx:
        assert not await tx.receipts.get("completion", "run")
