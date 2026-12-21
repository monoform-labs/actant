"""An inbox can grow while two workers disagree about the need to compact."""

import asyncio
from dataclasses import replace

import pytest
from runtime_fixtures import running_runtime, static_agents, lose_first_turn_heartbeats
from temporalio import activity
from temporalio.worker import Replayer
from test_workflow_thread import _agent

from actant.infra.blocks import TextBlock
from actant.llm.messages import Message
from actant.llm.providers.fake import FakeLLM, FakeResponse
from actant.runtime import ActivityTimeouts
from actant.runtime.completion import RunCompletion
from actant.runtime.gate import TurnStart
from actant.runtime.stores import RuntimeStores
from actant.runtime.temporal.activities import ActivityContext
from actant.runtime.temporal.activities.runs import RunActivities
from actant.runtime.temporal.types import (
    CompactionConfig,
    InboundMessage,
    RunTurnInput,
    StartRunInput,
    TurnResult,
)
from actant.runtime.temporal.workflow import AgentThreadWorkflow


@pytest.mark.parametrize("timing", ["prepare", "summary", "summary_error"])
async def test_refusal_during_compaction_preserves_interleaved_signals(
    runtime_stores: RuntimeStores, timing: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    lose_first_turn_heartbeats(monkeypatch)
    blocked, saved, sent = asyncio.Event(), asyncio.Event(), asyncio.Event()
    completions: list[RunCompletion] = []
    outcomes: list[TurnResult] = []

    async def gate(turn: TurnStart) -> str | None:
        if activity.info().attempt == 1:
            await asyncio.wait_for(blocked.wait(), 15)
            return "no credit"
        return None

    async def hold_retry() -> None:
        blocked.set()
        await asyncio.wait_for(sent.wait(), 15)

    async def prepare(messages: list[Message]) -> list[Message]:
        if activity.info().attempt == 2 and timing == "prepare":
            await hold_retry()
        return messages

    async def completed(completion: RunCompletion) -> None:
        completions.append(completion)

    class Summarizer(FakeLLM):
        async def complete(self, *args, **kwargs):
            assert activity.info().activity_type == "compact_context"
            await hold_retry()
            if timing == "summary_error":
                raise RuntimeError("the gate refused while the summary failed")
            return await super().complete(*args, **kwargs)

    model = Summarizer([FakeResponse(text="summary")], context_window_tokens=10_000)
    agent = _agent(model)
    await runtime_stores.messages.append_user(agent.id, "t", "before")
    await runtime_stores.messages.append_assistant(
        agent.id,
        "t",
        "previous",
        Message(role="assistant", content="earlier reply", input_tokens=9500, output_tokens=20),
    )
    context = ActivityContext(
        stores=runtime_stores,
        resolve_agent=static_agents({agent.id: agent}),
        turn_gate=gate,
        message_preprocessor=prepare,
        run_completion_handler=completed,
    )
    runs = RunActivities(context)

    @activity.defn(name="run_turn")
    async def run_turn(payload: RunTurnInput) -> TurnResult:
        result = await runs.run_turn(payload)
        outcomes.append(result)
        if result.stop_reason == "no credit" and activity.info().attempt == 1:
            saved.set()
        return result

    report = TextBlock(text="report")
    async with running_runtime(
        context,
        run_turn,
        activity_timeouts=ActivityTimeouts(turn_heartbeat_s=1),
        interleave_inbox=True,
        context_compaction=CompactionConfig(),
    ) as runtime:
        workflow_id = await runtime.send_message(agent.id, "t", "first", tag="opening")
        handle = runtime.client.get_workflow_handle(workflow_id)
        try:
            await asyncio.wait_for(saved.wait(), 20)
            for _ in range(2):
                await runtime.send_message(agent.id, "t", [report], key="one", tag="child")
            await runtime.send_message(agent.id, "t", "third", key="two", tag="next")
        finally:
            sent.set()
        assert await asyncio.wait_for(handle.result(), 30) == "stopped"
        history = await handle.fetch_history()

    rows = await runtime_stores.messages.list_for_thread(agent.id, "t")
    assert [(m.tag, m.content) for m in rows if m.tag] == [
        ("opening", "first"),
        ("child", [report]),
        ("next", "third"),
    ]
    assert [(c.outcome, c.stop_reason) for c in completions] == [("exhausted", "no credit")] * 2
    assert sum(t.unconsumed for t in outcomes) == (0 if timing == "prepare" else 2)
    assert all(m.kind != "compaction" for m in rows)
    assert len(model.calls) == (1 if timing == "summary" else 0)
    await Replayer(workflows=[AgentThreadWorkflow]).replay_workflow(history)


@pytest.mark.parametrize("compacted", [False, True])
async def test_recovered_answer_counts_only_input_before_its_finish_reminder(
    runtime_stores: RuntimeStores, compacted: bool
) -> None:
    model = FakeLLM([FakeResponse(text="still working")])
    agent = replace(_agent(model), completion="terminal")
    runs = RunActivities(
        ActivityContext(stores=runtime_stores, resolve_agent=static_agents({agent.id: agent}))
    )
    await runs.start_run(StartRunInput(agent.id, "t", "run", 3))
    payload = RunTurnInput(agent.id, "t", "run", "turn", 1, [InboundMessage("first")])
    assert (await runs.run_turn(payload)).reminded
    expanded = replace(
        payload,
        admitted=not compacted,
        compacted=compacted,
        new_messages=[*payload.new_messages, InboundMessage("second")],
    )
    result = await runs.run_turn(expanded)
    assert result.reminded and result.unconsumed == 1
    assert len(model.calls) == 1
