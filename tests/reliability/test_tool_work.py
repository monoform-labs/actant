"""Count the complete path from a recorded decision to each committed tool result."""

from dataclasses import replace
from uuid import uuid4

from runtime_fixtures import postgres_stores
from sql_work import measure
from test_workflow_thread import _tool_call
from worker_fixtures import context

from actant import tool
from actant.llm.providers.fake import FakeLLM, FakeResponse
from actant.runtime.temporal.activities import TemporalRuntimeActivities
from actant.runtime.temporal.types import (
    AdmitInput,
    ExecuteInput,
    RunTurnInput,
    StartRunInput,
    ToolGroupInput,
    ThreadInput,
)


async def test_tool_group_work():
    size = 32
    invoked = []

    @tool
    async def place(item: int) -> str:
        """Place an item once."""
        invoked.append(item)
        return f"item {item}"

    calls = [
        replace(_tool_call("place", '{"item":' + str(i) + "}"), id=f"call{i:02}")
        for i in range(size)
    ]
    model = FakeLLM([FakeResponse(tool_calls=calls)])
    async with postgres_stores("tools_" + uuid4().hex) as stores:
        acts = TemporalRuntimeActivities(context(stores, model, [place]))
        await acts.runs.start_run(StartRunInput("a", "t", "r", 3))
        payload = RunTurnInput("a", "t", "r", "turn", 1)
        turn = await acts.runs.run_turn(payload)
        ids = [call.id for call in turn.tool_calls]
        assert len(ids) == size
        with measure(stores) as work:
            for key in ids:
                outcome = await acts.tools.admit_tool(AdmitInput("a", "t", "r", key))
                assert outcome.decision == "execute"
            for key in reversed(ids):
                result = await acts.tools.execute_tool(ExecuteInput("a", "t", "r", key))
                assert result.status == "completed"
        assert invoked == list(reversed(range(size)))
        assert 0 < work.statements <= 2400

        group = ToolGroupInput.for_turn(ThreadInput("a", "t"), turn)
        with measure(stores) as publish:
            await acts.tools.finalize_tool_group(group)
        with measure(stores) as replay:
            await acts.tools.finalize_tool_group(group)
        with measure(stores) as retry:
            assert await acts.runs.run_turn(payload) == turn
        assert 0 < publish.statements <= 20
        assert 0 < replay.statements <= 12
        assert 0 < retry.statements <= 7
        assert len(model.calls) == 1 and len(invoked) == size
        rows = await stores.messages.list_for_turn("a", "t", "turn")
        assert [(m.tool_call_id, m.name) for m in rows if m.role == "tool"] == [
            (key, "place") for key in sorted(ids)
        ]
