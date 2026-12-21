"""A completed request or a workflow round trip cannot grant a fresh model call."""

import asyncio
from dataclasses import replace
from unittest.mock import AsyncMock

import pytest
from worker_fixtures import context, transcript, worker

from actant.llm.messages import Message
from actant.llm.providers.fake import FakeLLM, FakeResponse
from actant.runtime.local import LocalThreadRuntime
from actant.runtime.temporal.activities.runs import RunActivities
from actant.runtime.temporal.types import (
    CompactionConfig,
    InboundMessage,
    RunTurnInput,
    StartRunInput,
    ThreadInput,
)


@pytest.mark.parametrize("flag", ["admitted", "compacted", "both", "control"])
async def test_worker_flags_do_not_substitute_for_an_eligibility_check(stores, flag):
    model = FakeLLM([FakeResponse(text="wrong")])
    gate = AsyncMock(return_value="")
    runs = RunActivities(context(stores, model, turn_gate=gate))
    await runs.start_run(StartRunInput("a", "t", "r", 5))
    original = RunTurnInput("a", "t", "r", "turn", 1, [InboundMessage("question")])
    payload = replace(
        original, admitted=flag in {"admitted", "both"}, compacted=flag in {"compacted", "both"}
    )
    held = await runs.run_turn(payload)
    assert held.held and held.stop_reason == ""
    assert await runs.run_turn(original) == held
    assert await transcript(stores) == [("user", "question")]
    assert not model.calls and gate.await_count == 1


@pytest.mark.parametrize("local", [False, True])
@pytest.mark.parametrize("reason", ["out of credit", ""])
async def test_compaction_consumes_the_last_credit_before_the_answer(stores, local, reason):
    await stores.messages.append_user("a", "t", "history")
    await stores.messages.append_assistant(
        "a", "t", "prior", Message(role="assistant", content="earlier", input_tokens=9500)
    )
    model = FakeLLM(
        [FakeResponse(text="summary"), FakeResponse(text="overdraft")],
        context_window_tokens=10_000,
    )
    gated = []

    async def gate(turn):
        gated.append(turn.turn_id)
        return reason if model.calls else None

    completed = AsyncMock()
    ctx = context(stores, model, turn_gate=gate, run_completion_handler=completed)
    config = CompactionConfig()
    if local:
        await LocalThreadRuntime(ctx).run(
            ThreadInput("a", "t", context_compaction=config), [InboundMessage("new")]
        )
    else:
        async with worker(ctx, context_compaction=config) as (_, send):
            await asyncio.wait_for((await send("new")).result(), 15)
    [run] = await stores.runs.list_for_thread("a", "t")
    assert len(model.calls) == 1 and len(gated) == 2 and len(set(gated)) == 1
    assert run.status == "exhausted" and run.turn_count == 0 and run.stop_reason == reason
    assert completed.await_count == 1 and completed.await_args is not None
    assert completed.await_args.args[0].stop_reason == reason
    assert (await transcript(stores))[-1] == ("user", "new")


async def test_invalidated_model_reply_cannot_spend_another_request_on_prior_credit(stores):
    class Model(FakeLLM):
        async def complete(self, *args, **kwargs):
            reply = await super().complete(*args, **kwargs)
            if len(self.calls) == 1:
                await stores.messages.append_user("a", "t", "direct")
            return reply

    model = Model([FakeResponse(text="stale"), FakeResponse(text="overdraft")])
    gate = AsyncMock(side_effect=[None, "deny"])
    runs = RunActivities(context(stores, model, turn_gate=gate))
    await runs.start_run(StartRunInput("a", "t", "r", 4))
    result = await runs.run_turn(
        RunTurnInput("a", "t", "r", "turn", 1, [InboundMessage("question")])
    )
    assert result.held and result.stop_reason == "deny" and gate.await_count == 2
    assert len(model.calls) == 1 and (await stores.runs.get("r")).turn_count == 0
    assert await transcript(stores) == [("user", "question"), ("user", "direct")]
