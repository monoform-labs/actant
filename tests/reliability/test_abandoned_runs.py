"""A hard termination must not require a human to send a follow-up."""

import asyncio
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
from temporalio.client import WorkflowExecutionStatus as Status
from temporalio.service import RPCError, RPCStatusCode
from temporalio.testing import ActivityEnvironment
from worker_fixtures import PausedModel, context, wait, worker

from actant.runtime import AgentRuntime, TemporalRuntimeConfig, admission
from actant.runtime.notifications import read_completion
from actant.runtime.temporal.activities.runs import RunActivities
from actant.runtime.temporal.types import FinalizeRunInput, StartRunInput
from actant.runtime.types.threads import RunStatus, ThreadStatus


async def due(stores):
    async with stores.thread_transaction("a", "t") as tx:
        owner = await tx.receipts.get("owner", "current")
        assert owner and owner.ready_at is not None
        await tx.receipts.put(replace(owner, ready_at=0))
        return str(owner.data["run_id"])


async def test_a_hard_stop_after_claim_settles_without_another_submission(stores):
    model = PausedModel()
    callback = AsyncMock()
    async with worker(context(stores, model, run_completion_handler=callback)) as (runtime, send):
        old = await send("work")
        try:
            await wait(model.entered[0])
            run_id = await due(stores)
            assert await runtime.reconcile_pending() == 0  # A real, running owner.
            assert (await stores.threads.get("a", "t")).active_run_id == run_id
            await old.terminate(reason="test abandoned projection")
            assert (await old.describe()).status == Status.TERMINATED
            await due(stores)
            assert (
                sum(await asyncio.gather(runtime.reconcile_pending(), runtime.reconcile_pending()))
                == 1
            )
            assert await runtime.reconcile_pending() == 0
            thread = await stores.threads.get("a", "t")
            assert not thread.active_run_id and thread.status == ThreadStatus.FAILED
            assert (await stores.runs.get(run_id)).status == RunStatus.FAILED
            async with stores.thread_transaction("a", "t") as tx:
                [item] = await tx.receipts.ordered("inbox")
                result = admission.decode(tx, item).receipt
                assert result.state == "failed" and result.run_id == run_id
                completion = await tx.receipts.get("completion", run_id)
                assert completion and completion.state == "pending"
                assert read_completion(completion).outcome == "failed"
                await tx.receipts.put(replace(completion, ready_at=0))
            receiver = AgentRuntime(
                client=runtime.client,
                stores=stores,
                config=runtime.config,
                run_completion_handler=callback,
            )
            assert await receiver.reconcile_pending() == 1
        finally:
            model.release_all()
    callback.assert_awaited_once()
    assert [m.role for m in await stores.messages.list_for_thread("a", "t")] == ["user"]
    assert not await stores.due_receipts("owner", runtime._scope, before=1e12, limit=1)


@pytest.mark.parametrize(
    "outcome", ["forbidden", "missing", "wrong", "unknown", "concurrent", "closing"]
)
async def test_probe_is_advisory_and_cannot_follow_a_replacement(stores, outcome):
    from actant.runtime.interfaces.receipts import Receipt

    client = Mock(namespace="ns")
    runtime = AgentRuntime(
        client=client, stores=stores, config=TemporalRuntimeConfig(task_queue="queue")
    )
    acts = RunActivities(context(stores))
    env = ActivityEnvironment()
    env.info = replace(
        env.info,
        activity_type="start_run",
        namespace="ns",
        task_queue="queue",
        workflow_type="AgentThreadWorkflow",
        workflow_id="workflow",
        workflow_run_id="execution",
    )
    await env.run(acts.start_run, StartRunInput("a", "t", "old", 3))
    assert await due(stores) == "old"

    async def describe():
        # The proof must be collected outside the thread lock.
        async with asyncio.timeout(2):
            if outcome == "concurrent":
                await env.run(acts.finalize_run, FinalizeRunInput("a", "t", "old", "completed", 0))
                await acts.start_run(StartRunInput("a", "t", "new", 3))
            if outcome == "closing":
                async with stores.thread_transaction("a", "t") as tx:
                    await tx.receipts.put(Receipt("closing", "old", {}))
        if outcome in ("missing", "forbidden"):
            status = (
                RPCStatusCode.NOT_FOUND
                if outcome == "missing"
                else RPCStatusCode.PERMISSION_DENIED
            )
            raise RPCError("simulated", status, b"")
        return SimpleNamespace(
            id="workflow",
            run_id="different" if outcome == "wrong" else "execution",
            namespace="ns",
            task_queue="queue",
            close_time=1,
            status=None if outcome == "unknown" else Status.TERMINATED,
            workflow_type="AgentThreadWorkflow",
        )

    handle = client.get_workflow_handle.return_value
    handle.describe = AsyncMock(side_effect=describe)
    assert await runtime.reconcile_pending() == 0
    client.get_workflow_handle.assert_called_once_with("workflow", run_id="execution")
    handle.describe.assert_awaited_once()
    thread = await stores.threads.get("a", "t")
    assert thread.active_run_id == ("new" if outcome == "concurrent" else "old")
    assert thread.status == ThreadStatus.ACTIVE
    assert await runtime.reconcile_pending() == 0
    handle.describe.assert_awaited_once()


async def test_terminated_wait_with_pruned_run_repairs_its_transcript_once(stores):
    from actant.llm.providers.fake import FakeLLM, FakeResponse
    from actant.tools.calls import ToolCallStatus
    from test_retention import prune
    from test_workflow_cancel_finalization import _ParkTool
    from test_workflow_thread import _tool_call, _wait_for

    call = _tool_call("park")
    model = FakeLLM([FakeResponse(tool_calls=[call])])
    async with worker(context(stores, model, [_ParkTool()])) as (runtime, send):
        old = await send("wait")

        async def waiting():
            calls = await stores.tool_calls.get_open_for_thread("a", "t")
            return len(calls) == 1 and calls[0].status == ToolCallStatus.WAITING

        await _wait_for(waiting)
        run = await due(stores)
        await old.terminate(reason="pruning test")
        await prune(stores, run)
        assert await runtime.reconcile_pending() == 1
        assert await runtime.reconcile_pending() == 0
        with pytest.raises(KeyError):
            await stores.runs.get(run)
        assert (await stores.tool_calls.get(call.id)).status == ToolCallStatus.FAILED
        rows = await stores.messages.list_for_thread("a", "t")
        assert [m.role for m in rows] == ["user", "assistant", "tool"]
        assert rows[-1].tool_call_id == call.id
