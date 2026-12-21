"""An overlap may resolve the model before or after a durable decision."""

import asyncio

import pytest
from actant.llm.providers.fake import FakeLLM, FakeResponse
from actant.runtime import ActivityTimeouts
from actant.runtime.temporal.activities.runs import RunActivities
from actant.runtime.temporal.types import CompactionConfig, RunTurnInput, TurnResult
from worker_fixtures import context, worker
from temporalio import activity


@pytest.mark.parametrize("gate_reason", ["no credit", None], ids=["refusal", "reply"])
async def test_resolution_fails_only_on_retry_after_commit(stores, gate_reason):
    llm = FakeLLM([FakeResponse(text="durable")])
    callbacks = []

    async def complete(c):
        callbacks.append((c.outcome, c.stop_reason))

    async def gate(_):
        return gate_reason

    ctx = context(stores, llm, turn_gate=gate, run_completion_handler=complete)
    resolver = ctx.resolve_agent
    assert resolver is not None

    async def resolve(agent, thread):
        info = activity.info()
        if info.activity_type == "run_turn" and info.attempt > 1:
            raise RuntimeError("definition cache unavailable")
        return await resolver(agent, thread)

    ctx.resolve_agent = resolve
    runs = RunActivities(ctx)
    committed = []
    release = asyncio.Event()

    @activity.defn(name="run_turn")
    async def run_turn(payload: RunTurnInput) -> TurnResult:
        result = await runs.run_turn(payload)
        if activity.info().attempt == 1:
            committed.append((await stores.runs.get(payload.run_id)).stop_reason)
            await asyncio.wait_for(release.wait(), 25)
        return result

    async with worker(
        ctx,
        replace=[run_turn],
        activity_timeouts=ActivityTimeouts(turn_heartbeat_s=1),
        context_compaction=CompactionConfig(),
    ) as (_, send):
        try:
            handle = await send("question")
            result = await asyncio.wait_for(handle.result(), 20)
        finally:
            release.set()
    [run] = await stores.runs.list_for_thread("a", "t")
    assert run.stop_reason == gate_reason
    assert result == "stopped"
    assert committed == [gate_reason]
    assert callbacks == [("exhausted" if gate_reason else "completed", gate_reason)]
    assert len(llm.calls) == (0 if gate_reason else 1)
