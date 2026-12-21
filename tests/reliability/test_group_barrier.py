"""A later turn cannot abandon the previous tool group or report an early success."""

import pytest
from temporalio.exceptions import ApplicationError
from test_workflow_thread import _tool_call
from worker_fixtures import context

from actant import tool
from actant.llm.providers.fake import FakeLLM, FakeResponse
from actant.runtime.notifications import read_completion
from actant.runtime.temporal.activities import TemporalRuntimeActivities
from actant.runtime.temporal.types import (
    AdmitInput,
    ExecuteInput,
    FinalizeRunInput,
    RunTurnInput,
    StartRunInput,
    ThreadInput,
    ToolGroupInput,
)


@pytest.mark.parametrize("next_step", ["turn", "completed", "exhausted"])
@pytest.mark.parametrize("state", ["requested", "running", "waiting", "unpaired", "published"])
async def test_the_owning_group_must_settle_before_advancing(stores, next_step, state):
    @tool(approval="Proceed?" if state == "waiting" else None)
    async def place() -> str:
        """Run one operation."""
        return "ok"

    call = _tool_call("place")
    model = FakeLLM([FakeResponse(tool_calls=[call]), FakeResponse(text="reply")])
    acts = TemporalRuntimeActivities(context(stores, model, [place]))
    await acts.runs.start_run(StartRunInput("a", "t", "r", 3))
    turn = await acts.runs.run_turn(RunTurnInput("a", "t", "r", "one", 1))
    group = ToolGroupInput.for_turn(ThreadInput("a", "t"), turn)
    if state != "requested":
        await acts.tools.admit_tool(AdmitInput("a", "t", "r", call.id))
    if state in {"unpaired", "published"}:
        await acts.tools.execute_tool(ExecuteInput("a", "t", "r", call.id))
    if state == "published":
        await acts.tools.finalize_tool_group(group)
    if next_step == "turn":
        payload = RunTurnInput("a", "t", "r", "two", 2)
        if state != "published":
            with pytest.raises(ApplicationError, match="group"):
                await acts.runs.run_turn(payload)
            assert len(model.calls) == 1
            async with stores.thread_transaction("a", "t") as tx:
                head = await tx.receipts.get("turn_head", "r")
                assert head and head.data["turn_id"] == "one"
            return
        assert (await acts.runs.run_turn(payload)).turn_index == 2
        assert len(model.calls) == 2
    else:
        await acts.runs.finalize_run(FinalizeRunInput("a", "t", "r", next_step, 1))
        async with stores.thread_transaction("a", "t") as tx:
            row = await tx.receipts.get("completion", "r")
            assert row and read_completion(row).outcome == (
                next_step if state == "published" else "failed"
            )
        [pair] = [m for m in await stores.messages.list_for_thread("a", "t") if m.role == "tool"]
        assert pair.tool_call_id == call.id
        assert not await stores.tool_calls.get_open_for_thread("a", "t")
