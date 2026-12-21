"""Drive a real timeout while request preparation diverges across attempts."""

import asyncio

from actant.llm.messages import Message
from actant.llm.providers.fake import FakeLLM, FakeResponse
from actant.runtime import ActivityTimeouts
from actant.runtime.temporal.activities.runs import RunActivities
from actant.runtime.temporal.types import CompactionConfig, RunTurnInput, TurnResult
from worker_fixtures import context, wait, worker
from runtime_fixtures import lose_first_turn_heartbeats
from temporalio import activity


async def test_answer_must_cover_the_admitted_batch(stores, monkeypatch):
    lose_first_turn_heartbeats(monkeypatch)
    started, larger, stored = asyncio.Event(), asyncio.Event(), asyncio.Event()
    attempts = []
    delivered = []

    async def completed(c):
        delivered.append(c.outcome)

    class Model(FakeLLM):
        async def complete(self, *args, **kwargs):
            snapshot = await super().complete(*args, **kwargs)
            if snapshot.content == "first only":
                started.set()
                await wait(larger)
            if snapshot.content == "both":
                larger.set()
                await wait(stored)
            return snapshot

    model = Model(
        [FakeResponse(text=t) for t in ("first only", "summary", "both", "follow-up")],
        context_window_tokens=10_000,
    )
    await stores.messages.append_user("a", "t", "earlier")
    await stores.messages.append_assistant(
        "a",
        "t",
        "prior",
        Message(role="assistant", content="last", input_tokens=7000, output_tokens=20),
    )
    ctx = context(stores, model, run_completion_handler=completed)
    runs = RunActivities(ctx)

    @activity.defn(name="run_turn")
    async def run_turn(payload: RunTurnInput) -> TurnResult:
        result = await runs.run_turn(payload)
        attempts.append(
            (
                activity.info().attempt,
                len(payload.new_messages),
                bool(result.compaction),
                getattr(result, "unconsumed", None),
            )
        )
        if not result.compaction and not payload.compacted and started.is_set():
            stored.set()
        return result

    async with worker(
        ctx,
        replace=[run_turn],
        interleave_inbox=True,
        activity_timeouts=ActivityTimeouts(turn_heartbeat_s=2),
        context_compaction=CompactionConfig(threshold=0.8),
    ) as (runtime, send):
        handle = await send("first")
        try:
            await wait(started)
            # A direct report increases the size of the retry's request. The original
            # worker saw a small context and is still waiting for its model.
            await stores.messages.append_user("a", "t", "x" * 5_000, tag="direct")
            await runtime.send_message("a", "t", "second", key="two", tag="second")
            assert await asyncio.wait_for(handle.result(), 30) == "stopped"
        finally:
            larger.set()
            stored.set()
    rows = await stores.messages.list_for_thread("a", "t")
    answers = [m.content for m in rows if m.role == "assistant" and m.content != "last"]
    inputs = [[str(m.content)[:12] for m in req] for _, req, _ in model.calls]
    assert "second" not in inputs[0] and "second" in inputs[2]
    assert sum(m.tag == "second" for m in rows) == 1
    assert "both" in answers or "follow-up" in answers
    assert not ("first only" in answers and "both" in answers), (
        "two attempts published a decision for the same turn"
    )


async def test_exact_request_prefix_controls_recovery_for_equal_text(stores):
    from dataclasses import replace

    import pytest
    from actant.runtime.temporal.types import InboundMessage, StartRunInput
    from temporalio.exceptions import ApplicationError

    model = FakeLLM([FakeResponse(text="answer")])
    runs = RunActivities(context(stores, model))
    await runs.start_run(StartRunInput("a", "t", "run", 4))
    first = InboundMessage("same", key="first")
    second = InboundMessage("same", key="second")
    payload = RunTurnInput("a", "t", "run", "turn", 1, [first])
    assert (await runs.run_turn(payload)).unconsumed == 0
    expanded = replace(payload, new_messages=[first, second], compacted=True)
    assert (await runs.run_turn(expanded)).unconsumed == 1
    with pytest.raises(ApplicationError, match="ordered input prefix"):
        await runs.run_turn(replace(expanded, new_messages=[second, first]))
    assert len(model.calls) == 1
    async with stores.thread_transaction("a", "t") as tx:
        receipt = await tx.receipts.get("turn", "turn")
        assert receipt is not None and receipt.state == "answered"
        assert receipt.data["revision"]
        inputs = receipt.data["inputs"]
        assert isinstance(inputs, list) and len(inputs) == 1
