"""A successful summary write with a lost activity acknowledgement."""

import asyncio

import pytest
from actant.llm.messages import Message
from actant.llm.providers.fake import FakeLLM, FakeResponse
from actant.runtime.temporal.activities.runs import RunActivities
from actant.runtime.temporal.types import (
    CompactContextInput,
    CompactionConfig,
    CompactionOutcome,
)
from worker_fixtures import context, worker
from temporalio import activity
from temporalio.exceptions import ApplicationError


@pytest.mark.parametrize("kept", [True, False], ids=["kept", "default"])
async def test_repeated_foreground_summary_after_write(stores, kept):
    await stores.messages.append_user("a", "t", "keep me", tag="brief")
    await stores.messages.append_assistant(
        "a", "t", "prior", Message(role="assistant", content="previous", input_tokens=9500)
    )
    callbacks = []

    async def completed(c):
        callbacks.append((c.outcome, c.stop_reason))

    model = FakeLLM(
        [FakeResponse(text="summary"), FakeResponse(text="second"), FakeResponse(text="third")],
        context_window_tokens=10_000,
    )
    ctx = context(stores, model, run_completion_handler=completed)
    runs = RunActivities(ctx)
    attempts = []

    @activity.defn(name="compact_context")
    async def compact_context(payload: CompactContextInput) -> CompactionOutcome | None:
        attempts.append(activity.info().attempt)
        outcome = await runs.compact_context(payload)
        if activity.info().attempt == 1:
            assert outcome is not None
            raise ApplicationError("result lost after compaction commit")
        return outcome

    config = CompactionConfig(keep=["brief"] if kept else [])
    async with worker(ctx, replace=[compact_context], context_compaction=config) as (_, send):
        handle = await send("unanswered")
        assert await asyncio.wait_for(handle.result(), 25) == "stopped"
    rows = await stores.messages.list_for_thread("a", "t")
    inputs = [m.content for m in rows if m.kind == "message" and m.role == "user"]
    total = sum(m.kind == "compaction" for m in rows)
    assert "unanswered" in inputs
    assert callbacks == [("completed", None)]
    assert total == 1


async def test_closed_summary_job_replays_before_agent_resolution(stores):
    from dataclasses import replace

    from actant.runtime.temporal.types import InboundMessage, RunTurnInput, StartRunInput

    await stores.messages.append_user("a", "t", "past", tag="brief")
    await stores.messages.append_assistant(
        "a", "t", "old", Message(role="assistant", content="last", input_tokens=9500)
    )
    model = FakeLLM([FakeResponse(text="summary")], context_window_tokens=10_000)
    ctx = context(stores, model)
    runs = RunActivities(ctx)
    await runs.start_run(StartRunInput("a", "t", "run", 3))
    config = CompactionConfig(keep=["brief"])
    turn = RunTurnInput(
        "a", "t", "run", "turn", 1, [InboundMessage("question")], context_compaction=config
    )
    trigger = (await runs.run_turn(turn)).compaction
    assert trigger and trigger.source_revision
    job = CompactContextInput("a", "t", "run", "turn", 1, trigger, config)
    stored = await runs.compact_context(job)
    assert stored is not None
    # A different job for the obsolete prefix must remeasure, even if the
    # original boundary survived as a kept message.
    other = replace(job, config=replace(config, keep=["other"]))
    assert await runs.compact_context(other) is None

    async def unavailable(*args):
        raise RuntimeError("definition is gone")

    ctx.resolve_agent = unavailable
    assert await runs.compact_context(job) == stored
    assert len(model.calls) == 1
    assert (
        sum(m.kind == "compaction" for m in await stores.messages.list_for_thread("a", "t")) == 1
    )
