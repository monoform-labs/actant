"""Adjacent-branch controls for stored reasons and refused input."""

from dataclasses import replace

from actant.llm.providers.fake import FakeLLM
from actant.runtime.temporal.activities.runs import RunActivities
from actant.runtime.temporal.types import (
    CompactionConfig,
    FinalizeRunInput,
    InboundMessage,
    RunTurnInput,
    StartRunInput,
)
from worker_fixtures import context
from temporalio.testing import ActivityEnvironment


async def test_gate_decision_survives_a_changed_gate(stores):
    calls = []

    async def gate(_):
        reason = "daily limit" if not calls else "other reason"
        calls.append(reason)
        return reason

    model = FakeLLM([])
    acts = RunActivities(context(stores, model, turn_gate=gate))
    await acts.start_run(StartRunInput("a", "t", "run", 5))
    request = RunTurnInput(
        "a",
        "t",
        "run",
        "ask",
        1,
        [InboundMessage("one", tag="a"), InboundMessage("one", tag="b")],
        context_compaction=CompactionConfig(),
    )
    first = await acts.run_turn(request)
    env = ActivityEnvironment()
    env.info = replace(env.info, attempt=2)
    second = await env.run(acts.run_turn, request)
    saved = (await stores.runs.get("run")).stop_reason
    tags = [m.tag for m in await stores.messages.list_for_thread("a", "t")]
    assert tags == ["a", "b"] and not model.calls
    assert first.stop_reason == second.stop_reason == saved == "daily limit"
    assert len(calls) == 1


async def test_failed_finalization_redelivered_with_different_reason(stores):
    delivered = []

    async def notify(c):
        delivered.append((c.outcome, c.stop_reason))

    acts = RunActivities(context(stores, run_completion_handler=notify))
    await acts.start_run(StartRunInput("a", "t", "run", 5))
    failure = FinalizeRunInput("a", "t", "run", "failed", 0, "first")
    await acts.finalize_run(failure)
    retry = replace(failure, stop_reason="later")
    pending = await acts.finalize_run(retry)
    if pending:
        await acts.notify_run_completed(retry)
    row = await stores.runs.get("run")
    assert row.status.value == "failed" and row.stop_reason == "first"
    assert delivered == [("failed", "first")]


async def test_empty_reason_is_still_a_refusal(stores):
    """The gate contract reserves None for admission."""
    import asyncio

    from worker_fixtures import worker

    async def refuse(_):
        return ""

    observed = []

    async def notify(c):
        observed.append((c.outcome, c.stop_reason))

    llm = FakeLLM([])
    ctx = context(stores, llm, turn_gate=refuse, run_completion_handler=notify)
    async with worker(ctx, context_compaction=CompactionConfig()) as (_, send):
        handle = await send("please retain")
        await asyncio.wait_for(handle.result(), 12)
    stored = [m.content for m in await stores.messages.list_for_thread("a", "t")]
    assert observed == [("exhausted", "")] and not llm.calls
    assert stored == ["please retain"]


async def test_local_gate_preserves_empty_reason_and_rejects_invalid_types(stores):
    from actant.runtime.local import LocalThreadRuntime
    from actant.runtime.temporal.types import ThreadInput

    responses = iter(("", False))

    async def gate(_):
        return next(responses)

    model = FakeLLM([])
    runtime = LocalThreadRuntime(context(stores, model, turn_gate=gate))
    payload = ThreadInput("a", "t", 3)
    first = await runtime.run(payload, [InboundMessage("first")])
    assert (first.outcome.value, first.stop_reason, first.turn_count) == ("exhausted", "", 0)
    second = await runtime.run(payload, [InboundMessage("second")])
    assert second.outcome.value == "failed"
    assert "TurnGate" in str(second.stop_reason)
    assert not model.calls
