"""Interrupt a turn on each side of the transaction that decides its inputs."""

import asyncio

import pytest
from actant.llm.providers.fake import FakeLLM, FakeResponse
from actant.runtime import admission
from actant.runtime.temporal.activities.runs import RunActivities
from actant.runtime.temporal.types import CompactionConfig, RunTurnInput, StartRunInput, TurnResult
from worker_fixtures import context, worker
from temporalio import activity
from temporalio.exceptions import ApplicationError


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
    attempts = []

    @activity.defn(name="run_turn")
    async def run_turn(payload: RunTurnInput) -> TurnResult:
        attempt = activity.info().attempt
        attempts.append(attempt)
        result = await runs.run_turn(payload)
        if attempt == 1:
            committed.append((await stores.runs.get(payload.run_id)).stop_reason)
            # A short heartbeat can expire before the transaction commits. Lose
            # only the reply, so a retry must reuse the stored decision.
            raise ApplicationError("lost reply after committing the turn")
        return result

    async with worker(ctx, replace=[run_turn], context_compaction=CompactionConfig()) as (_, send):
        handle = await send("question")
        result = await asyncio.wait_for(handle.result(), 20)
    assert attempts == [1, 2]
    [run] = await stores.runs.list_for_thread("a", "t")
    assert run.stop_reason == gate_reason
    assert result == "stopped"
    assert committed == [gate_reason]
    assert callbacks == [("exhausted" if gate_reason else "completed", gate_reason)]
    assert len(llm.calls) == (0 if gate_reason else 1)


async def test_interrupted_refusal_leaves_the_whole_batch_claimed(stores, monkeypatch):
    from test_batch_replay import admit

    from actant.runtime.temporal.activities import runs

    async def refuse(_):
        return "no credit"

    runner = RunActivities(context(stores, turn_gate=refuse))
    batch = [await admit(stores, text) for text in ("first", "second")]
    await runner.start_run(StartRunInput("a", "t", "run", 3, opening=batch))
    turn = RunTurnInput("a", "t", "run", "turn", 1, batch, context_compaction=CompactionConfig())
    decide = runs.decide

    async def interrupt(*args, **kwargs):
        await decide(*args, **kwargs)
        raise asyncio.CancelledError

    with monkeypatch.context() as patch:
        patch.setattr(runs, "decide", interrupt)
        with pytest.raises(asyncio.CancelledError):
            await runner.run_turn(turn)

    assert not await stores.messages.list_for_thread("a", "t")
    assert (await stores.runs.get("run")).stop_reason is None
    async with stores.thread_transaction("a", "t") as tx:
        pending = await tx.receipts.get("turn", "turn")
        assert pending and pending.state == "preparing" and "result" not in pending.data
        await admission.verify_inputs(tx, "run", batch)

    result = await runner.run_turn(turn)
    assert result.held and result.stop_reason == "no credit"
    assert await runner.run_turn(turn) == result
    rows = await stores.messages.list_for_thread("a", "t")
    assert [m.content for m in rows] == ["first", "second"]
    async with stores.thread_transaction("a", "t") as tx:
        held = await tx.receipts.ordered("inbox", state="held")
        assert [r.key for r in held] == [m.request_id for m in batch]
