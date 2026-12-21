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
    assert gates == ["turn"] and (await stores.runs.get("run")).turn_count == 1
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
