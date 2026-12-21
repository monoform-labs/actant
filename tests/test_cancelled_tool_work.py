"""Concurrent tool-result publication and repair of missing pairs."""

import asyncio
from unittest.mock import AsyncMock, create_autospec

from actant.infra.sandbox.base import SandboxProvider, SandboxSpec
from actant.infra.sandbox.registry import SandboxRegistry

import pytest

from runtime_fixtures import static_agents
from test_workflow_thread import _EchoTool, _agent, _tool_call

from actant import tool
from actant.llm.providers.fake import FakeLLM, FakeResponse
from actant.runtime.cancellation import record_cancelled
from actant.runtime.stores import RuntimeStores
from actant.runtime.temporal.activities import ActivityContext
from actant.runtime.temporal.activities.runs import RunActivities
from actant.runtime.temporal.activities.tools import ToolActivities
from actant.runtime.temporal.types import (
    AdmitDecision,
    AdmitInput,
    DeferredToolResolution,
    ExecuteInput,
    ResolveToolInput,
    FinalizeRunInput,
    RunTurnInput,
    StartRunInput,
)
from actant.tools.base import ToolResult
from actant.tools.calls import ToolCallStatus


async def test_group_finalization_and_cancellation_publish_one_winning_result(
    runtime_stores: RuntimeStores,
) -> None:
    stores = runtime_stores
    call = _tool_call("echo")
    agent = _agent(FakeLLM([FakeResponse(tool_calls=[call])]))
    runs = RunActivities(
        ActivityContext(stores=stores, resolve_agent=static_agents({agent.id: agent}))
    )
    await runs.start_run(StartRunInput(agent.id, "t", "r", 5))
    await runs.run_turn(RunTurnInput(agent.id, "t", "r", "turn", 1))
    result = {"output": "already done"}
    await stores.tool_calls.update_status(call.id, ToolCallStatus.COMPLETED, result=result)
    _, published = await asyncio.gather(
        record_cancelled(stores, agent.id, "t"),
        asyncio.gather(
            *(
                stores.messages.append_tool_result(agent.id, "t", "turn", call.id, "echo", result)
                for _ in range(5)
            )
        ),
    )
    messages = await stores.messages.list_for_thread(agent.id, "t")
    assert [m.role for m in messages] == ["assistant", "tool"]
    assert messages[-1].tool_call_id == call.id and "already done" in str(messages[-1].content)
    assert {item.id for item in published} == {messages[-1].id}
    assert await stores.messages.list_for_turn(agent.id, "t", "turn") == messages
    assert (await stores.tool_calls.get(call.id)).result == result


async def test_repair_skips_results_already_published(
    runtime_stores: RuntimeStores, monkeypatch: pytest.MonkeyPatch
) -> None:
    stores = runtime_stores
    first, second = _tool_call("echo"), _tool_call("echo")
    agent = _agent(FakeLLM([FakeResponse(tool_calls=[first, second])]))
    runs = RunActivities(
        ActivityContext(stores=stores, resolve_agent=static_agents({agent.id: agent}))
    )
    await runs.start_run(StartRunInput(agent.id, "t", "r", 5))
    await runs.run_turn(RunTurnInput(agent.id, "t", "r", "turn", 1))
    result = {"result": "done"}
    await stores.tool_calls.update_status(first.id, ToolCallStatus.COMPLETED, result=result)
    await stores.messages.append_tool_result(agent.id, "t", "turn", first.id, "echo", result)
    writes: list[str] = []
    original = type(stores.messages).append_tool_result

    async def observed(self, agent_id, thread_id, turn_id, call_id, name, value):
        writes.append(call_id)
        return await original(self, agent_id, thread_id, turn_id, call_id, name, value)

    monkeypatch.setattr(type(stores.messages), "append_tool_result", observed)
    await runs.finalize_run(FinalizeRunInput(agent.id, "t", "r", "failed", 1))
    assert writes == [second.id]
    assert await stores.messages.tool_result_ids(agent.id, "t") == {first.id, second.id}
    assert await stores.messages.tool_result_ids("other", "t") == set()


async def test_cancellation_during_tool_setup_prevents_execution(
    runtime_stores: RuntimeStores, monkeypatch: pytest.MonkeyPatch
) -> None:
    stores = runtime_stores
    tool = _EchoTool()
    call = _tool_call("echo")
    agent = _agent(FakeLLM([FakeResponse(tool_calls=[call])]), tools=[tool])
    context = ActivityContext(stores=stores, resolve_agent=static_agents({agent.id: agent}))
    runs, tools = RunActivities(context), ToolActivities(context)
    await runs.start_run(StartRunInput(agent.id, "t", "r", 5))
    await runs.run_turn(RunTurnInput(agent.id, "t", "r", "turn", 1))
    admit = AdmitInput(agent.id, "t", "r", call.id)
    assert (await tools.admit_tool(admit)).decision == AdmitDecision.EXECUTE
    invocation = AsyncMock()
    invocation.execute.return_value = ToolResult.ok({})

    async def build(*args):
        # Opening a sandbox and building an invocation can outlive the run.
        await record_cancelled(stores, agent.id, "t")
        return invocation

    builder = AsyncMock(side_effect=build)
    monkeypatch.setattr(tool, "build", builder)
    await tools.execute_tool(ExecuteInput(agent.id, "t", "r", call.id))
    invocation.execute.assert_not_awaited()
    assert (await tools.admit_tool(admit)).decision == AdmitDecision.DENY
    builder.assert_awaited_once()


async def test_cancellation_during_approval_setup_prevents_effect(runtime_stores: RuntimeStores):
    stores = runtime_stores
    effects: list[str] = []

    @tool(approval="Apply change?")
    async def apply_change() -> str:
        """Apply one change."""
        effects.append("applied")
        return "done"

    call = _tool_call("apply_change")
    agent = _agent(FakeLLM([FakeResponse(tool_calls=[call])]), tools=[apply_change])
    ctx = ActivityContext(stores=stores, resolve_agent=static_agents({agent.id: agent}))
    runs, tools = RunActivities(ctx), ToolActivities(ctx)
    await runs.start_run(StartRunInput(agent.id, "t", "r", 5))
    await runs.run_turn(RunTurnInput(agent.id, "t", "r", "turn", 1))
    await tools.admit_tool(AdmitInput(agent.id, "t", "r", call.id))
    assert (await stores.tool_calls.get(call.id)).status is ToolCallStatus.WAITING

    async def resolve_during_cancel(agent_id: str, thread_id: str):
        await record_cancelled(stores, agent_id, thread_id)
        return agent

    ctx.resolve_agent = resolve_during_cancel
    approval = DeferredToolResolution(call.id, approved=True)
    await tools.resolve_tool(ResolveToolInput(agent.id, "t", "r", call.id, approval))
    assert not effects
    assert (await stores.tool_calls.get(call.id)).result == {
        "status": "cancelled",
        "reason": "session_cancelled",
    }


async def test_cancel_while_reading_deliverable_skips_publication(runtime_stores: RuntimeStores):
    stores = runtime_stores

    @tool
    async def deliver() -> ToolResult:
        """Publish a report."""
        return ToolResult.ok("done", terminal=True, deliverables=["report.txt"])

    call = _tool_call("deliver")
    agent = _agent(FakeLLM([FakeResponse(tool_calls=[call])]), tools=[deliver])
    sandbox, sink = AsyncMock(), AsyncMock()

    async def read(path: str):
        await record_cancelled(stores, agent.id, "t")
        return b"report"

    sandbox.read.side_effect = read
    sandbox.id = "provider-id"
    provider = create_autospec(SandboxProvider, instance=True)
    provider.open.return_value = provider.attach.return_value = sandbox
    sandboxes = SandboxRegistry({"test": provider}, stores.sandboxes)
    await sandboxes.open("box", SandboxSpec(backend="test"))
    ctx = ActivityContext(
        stores=stores,
        resolve_agent=static_agents({agent.id: agent}),
        sandboxes=sandboxes,
        artifact_sink=sink,
    )
    runs, tools = RunActivities(ctx), ToolActivities(ctx)
    await runs.start_run(StartRunInput(agent.id, "t", "r", 5, sandbox_id="box"))
    await runs.run_turn(RunTurnInput(agent.id, "t", "r", "turn", 1))
    await tools.admit_tool(AdmitInput(agent.id, "t", "r", call.id))
    await tools.execute_tool(ExecuteInput(agent.id, "t", "r", call.id))
    sandbox.read.assert_awaited_once_with("report.txt")
    sink.save.assert_not_awaited()
