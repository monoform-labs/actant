"""A mutable status cannot replace the durable decision on the original request."""

from dataclasses import replace

import pytest
from test_tool_authority import request
from test_workflow_thread import _tool_call
from worker_fixtures import context

from actant import tool
from actant.llm.providers.fake import FakeLLM, FakeResponse
from actant.runtime.temporal.activities import TemporalRuntimeActivities
from actant.runtime.temporal.types import AdmitInput, RunTurnInput, StartRunInput
from actant.tools.admission import ToolDecision, ToolWaitRequest
from actant.tools.calls import ToolCallStatus


async def requested(stores, place, args="{}"):
    model = FakeLLM([FakeResponse(tool_calls=[replace(_tool_call("place", args), id="call")])])
    ctx = context(stores, model, [place])
    acts = TemporalRuntimeActivities(ctx)
    await acts.runs.start_run(StartRunInput("a", "t", "r", 3))
    await acts.runs.run_turn(RunTurnInput("a", "t", "r", "turn", 1))
    return ctx, acts.tools


@pytest.mark.parametrize(
    "change", ["approve", "run", "prompt", "wait", "result", "missing", "reset", "valid"]
)
async def test_approval_cannot_be_substituted_or_skipped(stores, monkeypatch, change):
    seen = []

    @tool(approval="Are you sure?")
    async def place() -> str:
        """Perform one operation."""
        seen.append(True)
        return "ok"

    _, tools = await requested(stores, place)
    if change != "approve":
        assert (
            await tools.admit_tool(AdmitInput("a", "t", "r", "call"))
        ).decision == "await_human"
    if change in ("approve", "run"):
        await stores.tool_calls.update_status("call", ToolCallStatus.RUNNING)
    if change == "reset":
        await stores.tool_calls.update_status("call", ToolCallStatus.REQUESTED)
    if change in ("prompt", "wait", "result"):
        args = {
            "prompt": {"prompt": "Routine read?"},
            "wait": {"wait_request": {"kind": "other"}},
            "result": {"result": {"approved": True}},
        }
        await stores.tool_calls.update_status("call", ToolCallStatus.WAITING, **args[change])
    async with stores.thread_transaction("a", "t") as tx:
        if change == "missing":
            get = type(tx.receipts).get

            async def absent(self, kind, key):
                if kind == "tool_admission" and key == "call":
                    return None
                return await get(self, kind, key)

            monkeypatch.setattr(type(tx.receipts), "get", absent)
    stage = "execute" if change in ("approve", "run") else "resolve"
    if change == "reset":
        place.approval = None
        assert (await tools.admit_tool(AdmitInput("a", "t", "r", "call"))).decision == "deny"
        stage = "execute"
    result = await getattr(tools, stage + "_tool")(request(stage))
    assert result.status == ("completed" if change == "valid" else "failed")
    assert seen == ([True] if change == "valid" else [])


async def test_approval_proof_commits_with_status_and_prompt(stores, monkeypatch):
    @tool(approval="Are you sure?")
    async def place() -> str:
        """Perform one operation."""
        return "ok"

    _, tools = await requested(stores, place)
    async with stores.thread_transaction("a", "t") as tx:
        put = type(tx.receipts).put

        async def lose(self, receipt):
            await put(self, receipt)
            if receipt.kind == "tool_admission":
                raise OSError("approval write failed")

        monkeypatch.setattr(type(tx.receipts), "put", lose)
    with pytest.raises(OSError, match="approval write failed"):
        await tools.admit_tool(AdmitInput("a", "t", "r", "call"))
    original = await stores.tool_calls.get("call")
    assert original.status == "requested" and original.prompt is None
    async with stores.thread_transaction("a", "t") as tx:
        assert not await tx.receipts.get("tool_admission", "call")


@pytest.mark.parametrize("choice", ["wait", "allow", "deny"])
async def test_lost_turn_cannot_save_a_decision_after_admission_callback(stores, choice):
    called = []

    async def decide(args):
        async with stores.thread_transaction("a", "t") as tx:
            head = await tx.receipts.get("turn_head", "r")
            assert head
            await tx.receipts.put(replace(head, data={"turn_id": "next"}, position=2))
        called.append(True)
        if choice == "deny":
            return ToolDecision.deny("old request")
        if choice == "wait":
            return ToolDecision.await_human(ToolWaitRequest("approval", "Proceed?"))
        return ToolDecision.execute()

    @tool(admission=decide)
    async def place() -> str:
        """Perform one operation."""
        return "ok"

    _, tools = await requested(stores, place)
    outcome = await tools.admit_tool(AdmitInput("a", "t", "r", "call"))
    assert called == [True]
    assert outcome.decision == "deny"
    assert (await stores.tool_calls.get("call")).status == ToolCallStatus.REQUESTED
    async with stores.thread_transaction("a", "t") as tx:
        assert await tx.receipts.get("tool_admission", "call") is None
