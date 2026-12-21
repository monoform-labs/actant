"""A selected stop remains in force while the first cancellation RPC is delayed."""

import asyncio
from unittest.mock import AsyncMock

import pytest
from temporalio.worker import Replayer
from worker_fixtures import context, wait, worker, transcript

from actant.llm.providers.fake import FakeLLM, FakeResponse
from actant.runtime import admission, stops
from actant.runtime.temporal.types import CompactionConfig
from actant.runtime.temporal.workflow import AgentThreadWorkflow


@pytest.mark.parametrize("outcome", ["allow", "deny", "error", "model"])
@pytest.mark.parametrize("successor", [True, False])
async def test_stop_selected_during_gate_or_model_finishes_only_its_owner(
    stores, outcome, successor
):
    entered, release = asyncio.Event(), asyncio.Event()

    async def delay():
        entered.set()
        await wait(release)

    async def gate(turn):
        if outcome != "model" and not entered.is_set():
            await delay()
            if outcome == "error":
                raise RuntimeError("late refusal")
            if outcome == "deny":
                return "credit"
        return None

    class Model(FakeLLM):
        async def complete(self, *args, **kwargs):
            result = await super().complete(*args, **kwargs)
            if outcome == "model" and not entered.is_set():
                await delay()
            return result

    model = Model([FakeResponse(text="reply")] * 3)
    descendants = AsyncMock(return_value=True)
    completed = AsyncMock()
    ctx = context(
        stores,
        model,
        turn_gate=gate,
        cancel_descendants=descendants,
        run_completion_handler=completed,
    )
    async with worker(ctx, context_compaction=CompactionConfig(), interleave_inbox=True) as (
        runtime,
        send,
    ):
        first = await send("original")
        try:
            await wait(entered)
            async with stores.thread_transaction("a", "t") as tx:
                selected = await stops.select(
                    tx,
                    operation_id="stop",
                    request_id=None,
                    workflow_id=first.id,
                    scope=runtime._scope,
                )
            if successor:
                await runtime.submit_message("a", "t", "next", key="second")
            release.set()
            result = await asyncio.wait_for(first.result(), 18)
            assert result == ("stopped" if successor else "cancelled")
            await Replayer(workflows=[AgentThreadWorkflow]).replay_workflow(
                await first.fetch_history()
            )
        finally:
            release.set()
    assert len(model.calls) == int(outcome == "model") + int(successor)
    assert [data.args[0].outcome for data in completed.await_args_list] == ["cancelled"] + (
        ["completed"] if successor else []
    )
    descendants.assert_awaited_once()
    async with stores.thread_transaction("a", "t") as tx:
        stop = await stops.lookup(tx, "stop")
        assert stop and stop.state == "confirmed"
        original = await admission.lookup(tx, selected.targeted_requests[0])
        assert original and original.state == "cancelled"
        if successor:
            second = await admission.accepted_message(tx, "second")
            assert second and second[0].generation == 2 and second[0].state == "completed"
    assert [body for role, body in await transcript(stores) if role == "assistant"] == (
        ["reply"] if successor else []
    )


@pytest.mark.parametrize("compact", [True, False])
async def test_local_stop_observed_at_gate_reports_no_turn_or_refusal(stores, compact):
    from actant.runtime.local import LocalThreadRuntime
    from actant.runtime.temporal.types import InboundMessage, ThreadInput

    async def gate(turn):
        async with stores.thread_transaction("a", "t") as tx:
            await stops.select(
                tx, operation_id="local-stop", request_id=None, workflow_id="w", scope=""
            )
        return "late hold"

    model = FakeLLM([])
    completed = AsyncMock()
    driver = LocalThreadRuntime(
        context(stores, model, turn_gate=gate, run_completion_handler=completed)
    )
    result = await driver.run(
        ThreadInput("a", "t", context_compaction=CompactionConfig() if compact else None),
        [InboundMessage("stop")],
    )
    assert result.outcome == "cancelled" and result.stop_reason is None and result.turn_count == 0
    assert not model.calls
    [run] = await stores.runs.list_for_thread("a", "t")
    assert run.status == "cancelled" and run.turn_count == 0
    assert completed.await_args is not None and completed.await_args.args[0].outcome == "cancelled"
