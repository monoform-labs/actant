"""An abandoned tool worker should not reopen a resource after its owner closed it."""

from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import AsyncMock, create_autospec

from actant.infra.sandbox.base import SandboxProvider, SandboxSpec
from actant.infra.sandbox.registry import SandboxRegistry
from actant.llm.providers.fake import FakeLLM, FakeResponse
from actant.runtime.temporal.activities import TemporalRuntimeActivities
from actant.runtime.temporal.types import (
    AdmitInput,
    ApplyThreadCancellationInput,
    ExecuteInput,
    RunTurnInput,
    StartRunInput,
)
from worker_fixtures import context
from test_workflow_thread import _EchoTool, _tool_call


async def test_delayed_tool_resolution_cannot_reopen_closed_sandbox(stores):
    first = SimpleNamespace(id="before", close=AsyncMock())
    late = SimpleNamespace(id="late", close=AsyncMock())
    provider = create_autospec(SandboxProvider, instance=True)
    provider.open.side_effect = [first, late]
    registry = SandboxRegistry({"test": provider}, stores.sandboxes)
    call = _tool_call("echo")

    class Echo(_EchoTool):
        needs_sandbox = True

    tool = Echo()
    ctx = context(
        stores, FakeLLM([FakeResponse(tool_calls=[call])]), tools=[tool], sandboxes=registry
    )
    agent = replace(await ctx.agent("a", "t"), sandbox=SandboxSpec(backend="test"))
    acts = TemporalRuntimeActivities(ctx)

    async def resolve(*_):
        return agent

    ctx.resolve_agent = resolve
    await acts.runs.start_run(StartRunInput("a", "t", "r", 4))
    await acts.runs.run_turn(RunTurnInput("a", "t", "r", "turn", 1))
    await acts.tools.admit_tool(AdmitInput("a", "t", "r", call.id))
    assert provider.open.await_count == 1

    async def after_stop(*_):
        kwargs = {"run_id": "r"} if hasattr(ApplyThreadCancellationInput, "run_id") else {}
        await acts.threads.apply_thread_cancellation(
            ApplyThreadCancellationInput("a", "t", **kwargs)
        )
        first.close.assert_awaited_once()
        assert await stores.sandboxes.get("t") is None
        return agent

    ctx.resolve_agent = after_stop
    await acts.tools.execute_tool(ExecuteInput("a", "t", "r", call.id))
    saved = await stores.sandboxes.get("t")
    assert saved is None and provider.open.await_count == 1
