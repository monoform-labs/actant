"""An attempt Temporal considers lost can still finish after its replacement starts."""

import asyncio
from contextlib import asynccontextmanager
from dataclasses import replace

import pytest
from runtime_fixtures import static_agents
from temporalio.exceptions import ApplicationError
from temporalio.testing import ActivityEnvironment
from test_late_cancelled_turn import LateLLM
from test_workflow_thread import _RecordingEvents, _agent, _tool_call

from actant.llm.errors import StreamCancelled
from actant.llm.messages import Message
from actant.llm.providers.fake import FakeLLM, FakeResponse
from actant.runtime.cancellation import record_cancelled
from actant.runtime.gate import TurnStart
from actant.runtime.stores import RuntimeStores
from actant.runtime.temporal.activities import ActivityContext
from actant.runtime.temporal.activities.runs import FINISH_REMINDER, RunActivities
from actant.runtime.temporal.types import (
    CompactionConfig,
    InboundMessage,
    RunTurnInput,
    StartRunInput,
    TurnResult,
)


async def _retry(activities: RunActivities, payload: RunTurnInput) -> TurnResult:
    env = ActivityEnvironment()
    env.info = replace(env.info, attempt=2)
    return await env.run(activities.run_turn, payload)


@pytest.mark.parametrize("with_tools", [False, True])
async def test_overlapping_model_requests_return_only_the_committed_answer(
    runtime_stores: RuntimeStores, with_tools: bool
) -> None:
    waiting, release = asyncio.Event(), asyncio.Event()

    class SlowFirst(FakeLLM):
        async def complete(self, *args, **kwargs):
            answer = await super().complete(*args, **kwargs)
            if len(self.calls) == 1:
                waiting.set()
                await release.wait()
            return answer

    # The later request wins. The tool IDs are deliberately out of lexical order.
    calls = [_tool_call("echo"), _tool_call("echo")] if with_tools else []
    calls.sort(key=lambda c: c.id, reverse=True)
    model = SlowFirst(
        [
            FakeResponse(text="lost", tool_calls=[_tool_call("echo")]),
            FakeResponse(text="winner", tool_calls=calls),
        ]
    )
    agent = replace(_agent(model), completion="terminal")
    events = _RecordingEvents()
    runs = RunActivities(
        ActivityContext(
            stores=runtime_stores,
            resolve_agent=static_agents({agent.id: agent}),
            event_sink=events,
        )
    )
    await runs.start_run(StartRunInput(agent.id, "t", "r", 5))
    payload = RunTurnInput(agent.id, "t", "r", "turn", 1, [InboundMessage("go")])
    first = asyncio.create_task(runs.run_turn(payload))
    try:
        await asyncio.wait_for(waiting.wait(), 5)
        winner = await _retry(runs, payload)
    finally:
        release.set()
        late = await asyncio.wait_for(first, 5)

    assert late == winner == await _retry(runs, payload)
    assert [call.id for call in winner.tool_calls] == [call.id for call in calls]
    assert winner.reminded == (not with_tools)
    assert len(model.calls) == 2
    assert [value for kind, value in events.events if kind == "assistant"] == ["winner"]
    messages = await runtime_stores.messages.list_for_turn(agent.id, "t", "turn")
    assert [m.content for m in messages] == ["go", "winner"] + (
        [] if with_tools else [FINISH_REMINDER]
    )
    saved = await runtime_stores.tool_calls.get_by_run("r")
    assert {record.id for record in saved} == {call.id for call in calls}
    assert (await runtime_stores.runs.get("r")).turn_count == 1
    assert (await runtime_stores.threads.get(agent.id, "t")).turn_count == 1
    await record_cancelled(runtime_stores, agent.id, "t")
    stale = await _retry(runs, payload)
    assert stale.stop_reason and not stale.tool_calls and not stale.reminded
    assert len(model.calls) == 2


@pytest.mark.parametrize("cancelled", [False, True])
async def test_delayed_refusal_cannot_write_another_copy_or_into_a_new_run(
    runtime_stores: RuntimeStores, cancelled: bool
) -> None:
    waiting, release = asyncio.Event(), asyncio.Event()

    async def gate(turn: TurnStart) -> str:
        if not waiting.is_set():
            waiting.set()
            await release.wait()
        return "no credit"

    agent = _agent(FakeLLM([]))
    events = _RecordingEvents()
    runs = RunActivities(
        ActivityContext(
            stores=runtime_stores,
            resolve_agent=static_agents({agent.id: agent}),
            event_sink=events,
            turn_gate=gate,
        )
    )
    await runs.start_run(StartRunInput(agent.id, "t", "r", 5))
    payload = RunTurnInput(
        agent.id,
        "t",
        "r",
        "turn",
        1,
        [InboundMessage("same", tag="one"), InboundMessage("same", tag="two")],
        context_compaction=CompactionConfig(),
    )
    first = asyncio.create_task(runs.run_turn(payload))
    try:
        await asyncio.wait_for(waiting.wait(), 5)
        if cancelled:
            await record_cancelled(runtime_stores, agent.id, "t")
            await runs.start_run(StartRunInput(agent.id, "t", "next", 5))
        else:
            result = await _retry(runs, payload)
            assert result.stop_reason == "no credit"
    finally:
        release.set()
        await asyncio.wait_for(first, 5)
    messages = await runtime_stores.messages.list_for_thread(agent.id, "t")
    assert [m.tag for m in messages] == ([] if cancelled else ["one", "two"])
    assert [kind for kind, _ in events.events] == ([] if cancelled else ["user", "user"])


@pytest.mark.parametrize("late_refusal", [False, True])
async def test_worker_returning_from_a_slow_gate_reuses_the_answer(
    runtime_stores: RuntimeStores,
    late_refusal: bool,
) -> None:
    waiting, release = asyncio.Event(), asyncio.Event()

    async def gate(turn: TurnStart) -> str | None:
        if not waiting.is_set():
            waiting.set()
            await release.wait()
            if late_refusal:
                return "credit spent while waiting"
        return None

    model = FakeLLM([FakeResponse(text="winner"), FakeResponse(text="unnecessary")])
    agent = _agent(model)
    runs = RunActivities(
        ActivityContext(
            stores=runtime_stores, resolve_agent=static_agents({agent.id: agent}), turn_gate=gate
        )
    )
    await runs.start_run(StartRunInput(agent.id, "t", "r", 5))
    payload = RunTurnInput(agent.id, "t", "r", "turn", 1, [InboundMessage("go")])
    first = asyncio.create_task(runs.run_turn(payload))
    try:
        await asyncio.wait_for(waiting.wait(), 5)
        winner = await _retry(runs, payload)
    finally:
        release.set()
        late = await asyncio.wait_for(first, 5)
    assert late == winner
    assert len(model.calls) == 1


async def test_retry_refusal_wins_before_a_late_answer_can_add_calls(
    runtime_stores: RuntimeStores,
) -> None:
    model = LateLLM()
    agent = _agent(model)

    async def gate(turn: TurnStart) -> str | None:
        return "credit gone" if model.started.is_set() else None

    runs = RunActivities(
        ActivityContext(
            stores=runtime_stores, resolve_agent=static_agents({agent.id: agent}), turn_gate=gate
        )
    )
    await runs.start_run(StartRunInput(agent.id, "t", "r", 5))
    payload = RunTurnInput(agent.id, "t", "r", "turn", 1, [InboundMessage("go")])
    original = asyncio.create_task(runs.run_turn(payload))
    try:
        await asyncio.wait_for(model.started.wait(), 5)
        refusal = await _retry(runs, payload)
        assert refusal.stop_reason == "credit gone"
    finally:
        # The workflow has yet to finalize the refused run.
        model.release.set()
        late = await asyncio.wait_for(original, 5)
    assert late == refusal == await _retry(runs, payload)
    assert not await runtime_stores.tool_calls.get_by_run("r")
    assert (await runtime_stores.runs.get("r")).turn_count == 0
    assert [m.content for m in await runtime_stores.messages.list_for_thread(agent.id, "t")] == [
        "go"
    ]


async def test_interrupted_refusal_rolls_back_inputs_and_decision_together(
    runtime_stores: RuntimeStores, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def gate(turn: TurnStart) -> str:
        return "no credit"

    agent = _agent(FakeLLM([]))
    events = _RecordingEvents()
    runs = RunActivities(
        ActivityContext(
            stores=runtime_stores,
            resolve_agent=static_agents({agent.id: agent}),
            event_sink=events,
            turn_gate=gate,
        )
    )
    await runs.start_run(StartRunInput(agent.id, "t", "r", 5))
    payload = RunTurnInput(
        agent.id,
        "t",
        "r",
        "turn",
        1,
        [InboundMessage("one"), InboundMessage("two")],
        context_compaction=CompactionConfig(),
    )
    transaction = runtime_stores.thread_transaction

    @asynccontextmanager
    async def interrupt(*args, **kwargs):
        async with transaction(*args, **kwargs) as tx:
            yield tx
            if (await tx.runs.get("r")).stop_reason:
                raise asyncio.CancelledError

    with monkeypatch.context() as patch:
        patch.setattr(runtime_stores, "thread_transaction", interrupt)
        with pytest.raises(asyncio.CancelledError):
            await runs.run_turn(payload)
    assert not await runtime_stores.messages.list_for_thread(agent.id, "t")
    assert (await runtime_stores.runs.get("r")).stop_reason is None
    assert not events.events
    assert (await _retry(runs, payload)).stop_reason == "no credit"
    assert events.events == [("user", "one"), ("user", "two")]


@pytest.mark.parametrize("where", ["gate", "prepare", "model", "stream"])
async def test_losing_error_preserves_refusal_but_never_swallows_cancellation(
    runtime_stores: RuntimeStores, where: str
) -> None:
    first, retry, saved = asyncio.Event(), asyncio.Event(), asyncio.Event()

    async def fail() -> None:
        retry.set()
        await asyncio.wait_for(saved.wait(), 5)
        if where == "stream":
            raise StreamCancelled()
        raise ApplicationError("losing request failed", non_retryable=True)

    async def gate(turn: TurnStart) -> str | None:
        if not first.is_set():
            first.set()
            await asyncio.wait_for(retry.wait(), 5)
            return "no credit"
        if where == "gate":
            await fail()
        return None

    async def prepare(messages: list[Message]) -> list[Message]:
        if where == "prepare":
            await fail()
        return messages

    class FailedModel(FakeLLM):
        async def complete(self, *args, **kwargs):
            await fail()
            raise AssertionError("unreachable")

    agent = _agent(FailedModel([]))
    runs = RunActivities(
        ActivityContext(
            stores=runtime_stores,
            resolve_agent=static_agents({agent.id: agent}),
            turn_gate=gate,
            message_preprocessor=prepare,
        )
    )
    await runs.start_run(StartRunInput(agent.id, "t", "r", 5))
    payload = RunTurnInput(agent.id, "t", "r", "turn", 1, [InboundMessage("go")])
    original = asyncio.create_task(runs.run_turn(payload))
    await asyncio.wait_for(first.wait(), 5)
    losing = asyncio.create_task(_retry(runs, payload))
    try:
        winner = await asyncio.wait_for(original, 5)
        assert winner.stop_reason == "no credit"
    finally:
        saved.set()
    if where == "stream":
        with pytest.raises(ApplicationError, match="turn cancelled"):
            await losing
    else:
        assert await losing == winner
    assert (await runtime_stores.runs.get("r")).stop_reason == "no credit"
    assert [m.content for m in await runtime_stores.messages.list_for_thread(agent.id, "t")] == [
        "go"
    ]


async def test_retry_with_no_winner_keeps_the_original_error(
    runtime_stores: RuntimeStores,
) -> None:
    class Broken(FakeLLM):
        attempts = 0

        async def complete(self, *args, **kwargs):
            self.attempts += 1
            raise LookupError("request rejected")

    model = Broken([])
    agent = _agent(model)
    runs = RunActivities(
        ActivityContext(stores=runtime_stores, resolve_agent=static_agents({agent.id: agent}))
    )
    await runs.start_run(StartRunInput(agent.id, "t", "r", 5))
    payload = RunTurnInput(agent.id, "t", "r", "turn", 1, [InboundMessage("go")])
    with pytest.raises(ApplicationError, match="request rejected") as error:
        await _retry(runs, payload)
    assert error.value.type == "LookupError" and error.value.non_retryable
    assert model.attempts == 1
    assert (await runtime_stores.runs.get("r")).turn_count == 0
