"""A direct report arriving during preparation or inference changes the turn's input."""

import pytest
from temporalio.exceptions import ApplicationError
from test_workflow_thread import _tool_call
from worker_fixtures import context

from actant.llm.providers.fake import FakeLLM, FakeResponse
from actant.runtime.temporal.activities.decisions import fingerprint
from actant.runtime.temporal.activities.runs import RunActivities
from actant.runtime.temporal.types import (
    CompactionConfig,
    InboundMessage,
    RunTurnInput,
    StartRunInput,
)


@pytest.mark.parametrize("compact", [False, True])
@pytest.mark.parametrize("when", ["prepare", "provider"])
async def test_remeasure_before_publishing_stale_tool_or_answer(stores, compact, when):
    gates = []
    writes = []

    async def gate(turn):
        gates.append(turn.turn_id)

    async def direct():
        if not writes:
            writes.append(
                await stores.messages.append_user("a", "t", "latest report", tag="direct")
            )

    async def prepare(messages):
        if when == "prepare":
            await direct()
        return messages

    class Updating(FakeLLM):
        async def complete(self, *args, **kwargs):
            response = await super().complete(*args, **kwargs)
            if when == "provider":
                await direct()
            return response

    stale = FakeResponse(text="old", tool_calls=[_tool_call("stale")])
    final = FakeResponse(text="up to date")
    model = Updating([stale, final] if when == "provider" else [final])
    runs = RunActivities(context(stores, model, turn_gate=gate, message_preprocessor=prepare))
    await runs.start_run(StartRunInput("a", "t", "run", 3))
    request = RunTurnInput(
        "a",
        "t",
        "run",
        "turn",
        1,
        [InboundMessage("work")],
        context_compaction=CompactionConfig() if compact else None,
    )
    result = await runs.run_turn(request)
    assert not result.tool_calls and not await stores.tool_calls.get_by_run("run")
    assert gates == ["turn"] * (2 if when == "provider" else 1)
    assert (await stores.runs.get("run")).turn_count == 1
    messages = await stores.messages.list_for_thread("a", "t")
    assert messages[-1].content == "up to date"
    assert len(messages) == 3
    assert [m.content for m in model.calls[-1][1]] == [m.content for m in messages[:-1]]
    async with stores.thread_transaction("a", "t") as tx:
        row = await tx.receipts.get("turn", "turn")
        assert row and row.data["revision"] == fingerprint([m.id for m in messages[:-1]])
    assert await runs.run_turn(request) == result
    assert len(model.calls) == (2 if when == "provider" else 1)


async def test_unstable_context_has_a_bounded_failure(stores):
    class AlwaysChanging(FakeLLM):
        async def complete(self, *args, **kwargs):
            await stores.messages.append_user("a", "t", "new report")
            return await super().complete(*args, **kwargs)

    model = AlwaysChanging([FakeResponse(text="obsolete")] * 4)
    runs = RunActivities(context(stores, model))
    await runs.start_run(StartRunInput("a", "t", "run", 3))
    with pytest.raises(ApplicationError, match="context kept changing"):
        await runs.run_turn(RunTurnInput("a", "t", "run", "turn", 1, [InboundMessage("work")]))
    assert len(model.calls) == 3
    assert (await stores.runs.get("run")).turn_count == 0
    assert [m.content for m in await stores.messages.list_for_turn("a", "t", "turn")] == ["work"]


@pytest.mark.parametrize("change", ["listener", "provider", "control"])
@pytest.mark.parametrize("compact", [False, True])
async def test_rebuild_keeps_one_turn_start_and_resets_only_invalidated_streams(
    stores, change, compact
):
    events = []

    async def direct():
        await stores.messages.append_user("a", "t", "late note", tag="direct")

    class Sink:
        async def publish(self, channel, event):
            kind = event["type"]
            events.append(kind)
            if kind == "turn_start" and change == "listener" and events.count(kind) == 1:
                await direct()

    class Model(FakeLLM):
        async def complete(self, *args, **kwargs):
            answer = await super().complete(*args, **kwargs)
            if len(self.calls) == 1 and change == "provider":
                await direct()
            return answer

    stale = FakeResponse(text="obsolete", text_chunks=["old"])
    fresh = FakeResponse(text="up to date", text_chunks=["fresh"])
    model = Model([stale, fresh] if change == "provider" else [fresh])
    runs = RunActivities(context(stores, model, event_sink=Sink()))
    await runs.start_run(StartRunInput("a", "t", "r", 4))
    turn = RunTurnInput(
        "a",
        "t",
        "r",
        "turn",
        1,
        [InboundMessage("question")],
        context_compaction=CompactionConfig() if compact else None,
    )
    result = await runs.run_turn(turn)
    assert not result.stop_reason
    assert events == ["user_message", "turn_start"] + (
        ["text_delta", "stream_reset"] if change == "provider" else []
    ) + ["text_delta", "assistant_message"]
    assert len(model.calls) == (2 if change == "provider" else 1)
    assert [m.content for m in model.calls[-1][1]] == ["question"] + (
        ["late note"] if change != "control" else []
    )
    assert (await stores.messages.list_for_thread("a", "t"))[-1].content == "up to date"
