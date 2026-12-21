"""A malformed decision cannot occupy the one answer slot or run a callback."""

from dataclasses import replace

import pytest
from test_answer_owner import waiting
from test_execution_race import setup

from actant import tool
from actant.runtime.temporal.types import DeferredToolResolution, ResolveToolInput
from actant.tools.admission import ToolDecision, ToolWaitRequest
from actant.tools.calls import ToolCallStatus

_BAD = [
    {"approved": 1},
    {"approved": "false"},
    {"answer": True},
    {"answer": "hidden\x00secret"},
    {"payload": []},
    {"payload": {"x": float("nan")}},
    {"payload": {"x": (1, 2)}},
    {"payload": {"private": {5: False}}},
    {"payload": {"private": "\ud800"}},
]


@pytest.mark.parametrize("bad", _BAD)
async def test_reject_before_signalling(stores, bad):
    runtime, handle = await waiting(stores)
    with pytest.raises(ValueError) as rejected:
        await runtime.resolve_tool_call("a", "t", "call", **bad)
    assert "private" not in str(rejected.value) and "secret" not in str(rejected.value)
    handle.signal.assert_not_awaited()
    await runtime.resolve_tool_call("a", "t", "call", approved=False)
    handle.signal.assert_awaited_once()


@pytest.mark.parametrize("bad", _BAD)
async def test_reject_before_claim_or_callback(stores, bad):
    seen = []

    @tool(
        admission=lambda args: ToolDecision.await_human(ToolWaitRequest("custom", "Submit?")),
        resolve=lambda args, answer: seen.append(answer.approved) or "done",
    )
    async def place() -> str:
        """Perform an approved action."""
        return "ordinary"

    _, tools, sink, call = await setup(stores, place, ToolCallStatus.WAITING)
    answer = ResolveToolInput("a", "t", "run", "call", DeferredToolResolution("call", **bad))
    assert (await tools.resolve_tool(answer)).status == "failed"
    assert seen == []
    sink.publish.assert_not_awaited()
    assert await stores.tool_calls.get(call.id) == call
    async with stores.thread_transaction("a", "t") as tx:
        assert not await tx.receipts.get("effect", call.id)
    yes = replace(answer, resolution=DeferredToolResolution("call", approved=True))
    assert (await tools.resolve_tool(yes)).status == "completed"
    assert seen == [True]


async def test_default_resolution_output_cannot_override_the_actual_decision(stores):
    @tool(admission=lambda args: ToolDecision.await_human(ToolWaitRequest("custom", "Submit?")))
    async def place() -> str:
        """Receive an answer."""
        return "ordinary"

    _, tools, _, call = await setup(stores, place, ToolCallStatus.WAITING)
    response = DeferredToolResolution(
        "call",
        approved=False,
        answer="declined",
        payload={"answer": "ok", "approved": True, "extra": 12},
    )
    await tools.resolve_tool(ResolveToolInput("a", "t", "run", "call", response))
    result = (await stores.tool_calls.get(call.id)).result
    assert isinstance(result, dict)
    assert result["result"] == {"approved": False, "answer": "declined", "extra": 12}
