"""An RPC that catches a worker already closing must join the same cleanup."""

import asyncio
from unittest.mock import AsyncMock

import pytest
from temporalio import activity
from temporalio.client import WorkflowExecutionStatus
from temporalio.worker import Replayer
from worker_fixtures import context, wait, worker, transcript

from actant.llm.providers.fake import FakeLLM, FakeResponse
from actant.runtime import stops
from actant.runtime.temporal.activities import TemporalRuntimeActivities
from actant.runtime.temporal.types import (
    ApplyThreadCancellationInput,
    FinalizeRunInput,
    InboundMessage,
)
from actant.runtime.temporal.workflow import AgentThreadWorkflow


@pytest.mark.parametrize("pause", ["cleanup", "finalize"])
async def test_pending_cancel_rpc_cannot_interrupt_a_selected_stop(stores, pause):
    checking, decision, entered, release = [asyncio.Event() for _ in range(4)]

    async def gate(_):
        checking.set()
        await wait(decision)

    descendants = AsyncMock(return_value=True)
    model = FakeLLM([FakeResponse(text="fresh")])
    ctx = context(stores, model, turn_gate=gate, cancel_descendants=descendants)
    acts = TemporalRuntimeActivities(ctx)

    @activity.defn(name="apply_thread_cancellation")
    async def apply_thread_cancellation(payload: ApplyThreadCancellationInput) -> None:
        if pause == "cleanup":
            entered.set()
            await wait(release)
        await acts.threads.apply_thread_cancellation(payload)

    @activity.defn(name="finalize_run")
    async def finalize_run(payload: FinalizeRunInput) -> bool:
        if payload.outcome == "cancelled" and pause == "finalize":
            entered.set()
            await wait(release)
        return await acts.runs.finalize_run(payload)

    async with worker(ctx, replace=[apply_thread_cancellation, finalize_run]) as (runtime, send):
        first = await send("initial")
        try:
            await wait(checking)
            async with stores.thread_transaction("a", "t") as tx:
                stop = await stops.select(
                    tx,
                    operation_id="stop",
                    request_id=None,
                    workflow_id=first.id,
                    scope=runtime._scope,
                )
            assert stop.run_id
            assert await first.execute_update(
                AgentThreadWorkflow.prepare_cancellation, stop.run_id
            )
            await first.signal(AgentThreadWorkflow.inbound, InboundMessage("carried"))
            decision.set()
            await wait(entered)
            await first.cancel()
            if pause == "cleanup":
                # A query fences the cancellation while the remote activity waits.
                # A local activity owns the workflow task until it returns.
                await first.query(AgentThreadWorkflow.get_state)
            release.set()
            assert await asyncio.wait_for(first.result(), 15) == "stopped"
            assert (await first.describe()).status == WorkflowExecutionStatus.CONTINUED_AS_NEW
            history = await first.fetch_history()
            assert any(
                event.HasField("workflow_execution_cancel_requested_event_attributes")
                for event in history.events
            )
            await Replayer(workflows=[AgentThreadWorkflow]).replay_workflow(history)
        finally:
            decision.set()
            release.set()
    descendants.assert_awaited_once()
    async with stores.thread_transaction("a", "t") as tx:
        active = await stops.lookup(tx, "stop")
        assert active and active.state == "confirmed"
    assert [value for _, value in await transcript(stores)] == ["initial", "carried", "fresh"]
