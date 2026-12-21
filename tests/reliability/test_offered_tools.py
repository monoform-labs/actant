"""A tool introduced later must not turn an unoffered request into work."""

import asyncio
from dataclasses import replace
from unittest.mock import AsyncMock

import pytest
from test_workflow_thread import _tool_call
from worker_fixtures import context, worker

from actant import tool
from actant.llm.providers.fake import FakeLLM, FakeResponse
from actant.runtime.local import LocalThreadRuntime
from actant.runtime.temporal.types import InboundMessage, ThreadInput
from actant.tools.calls import ToolCallStatus


@pytest.mark.parametrize("local", [True, False])
@pytest.mark.parametrize("widen", ["register", "allow"])
async def test_later_grant_only_applies_to_a_new_request(stores, local, widen):
    seen = []

    @tool
    async def read() -> str:
        """Look up a value."""
        seen.append("read")
        return "ok"

    @tool
    async def place() -> str:
        """Submit a change."""
        seen.append("place")
        return "ok"

    class GrantAfterRequest(FakeLLM):
        async def complete(self, *args, **kwargs):
            reply = await super().complete(*args, **kwargs)
            if len(self.calls) == 1:
                if widen == "register":
                    agent.tools.register(place)
                else:
                    agent.tool_allowlist.add("place")
            return reply

    call = _tool_call("place")
    provider = GrantAfterRequest(
        [
            FakeResponse(tool_calls=[_tool_call("read"), call]),
            FakeResponse(tool_calls=[call]),
            FakeResponse(text="ok"),
        ]
    )
    sink = AsyncMock()
    ctx = context(
        stores, provider, [read] if widen == "register" else [read, place], event_sink=sink
    )
    agent = await ctx.agent("a", "t")
    if widen == "allow":
        agent = replace(agent, tool_allowlist={"read"})
    ctx.resolve_agent = AsyncMock(return_value=agent)
    if local:
        await LocalThreadRuntime(ctx).run(ThreadInput("a", "t"), [InboundMessage("do")])
    else:
        async with worker(ctx) as (_, send):
            await asyncio.wait_for((await send("do")).result(), 15)

    assert [len(c[2]) for c in provider.calls] == [1, 2, 2]
    assert seen == ["read", "place"]
    blocked = await stores.tool_calls.get(call.id)
    assert blocked.status == ToolCallStatus.BLOCKED
    assert isinstance(blocked.result, dict) and blocked.result["tool_call_id"] == call.id
    [run] = await stores.runs.list_for_thread("a", "t")
    assert run.status == "idle"
    rows = await stores.messages.list_for_thread("a", "t")
    assert len([m for m in rows if m.role == "tool"]) == 3
    [denial] = [m for m in rows if m.tool_call_id == call.id]
    assert "not offered" in str(denial.content)
    publications = [
        e.args[1]["type"]
        for e in sink.publish.await_args_list
        if e.args[1]["data"].get("tool_call_id") == call.id
    ]
    assert publications == ["tool_call", "tool_result"]


@pytest.mark.parametrize("approval", [False, True])
async def test_a_stale_admission_cannot_grant_a_new_tool(stores, approval):
    from actant.runtime.temporal.activities import TemporalRuntimeActivities
    from actant.runtime.temporal.types import (
        DeferredToolResolution,
        ExecuteInput,
        ExecuteStatus,
        ResolveToolInput,
        RunTurnInput,
        StartRunInput,
    )

    seen = []

    @tool(approval="Submit?" if approval else None)
    async def place() -> str:
        """Submit a change."""
        seen.append("place")
        return "ok"

    call = _tool_call("place")
    ctx = context(stores, FakeLLM([FakeResponse(tool_calls=[call])]))
    acts = TemporalRuntimeActivities(ctx)
    await acts.runs.start_run(StartRunInput("a", "t", "r", 3))
    await acts.runs.run_turn(RunTurnInput("a", "t", "r", "turn", 1))
    (await ctx.agent("a", "t")).tools.register(place)
    # A previous worker already marked it running or waiting.
    status = ToolCallStatus.WAITING if approval else ToolCallStatus.RUNNING
    assert await stores.tool_calls.update_status(call.id, status)
    if approval:
        answer = DeferredToolResolution(call.id, approved=True)
        outcome = await acts.tools.resolve_tool(ResolveToolInput("a", "t", "r", call.id, answer))
    else:
        outcome = await acts.tools.execute_tool(ExecuteInput("a", "t", "r", call.id))
    assert outcome.status == ExecuteStatus.FAILED and not seen
    assert "not offered" in str((await stores.tool_calls.get(call.id)).result)
