"""A stable tool schema can hide a different sandbox or changed privileges."""

from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import AsyncMock, create_autospec

import pytest
from test_workflow_thread import _tool_call
from worker_fixtures import context

from actant import tool
from actant.infra.sandbox import SandboxAccess
from actant.infra.sandbox.base import Sandbox, SandboxProvider, SandboxSpec
from actant.infra.sandbox.registry import SandboxRegistry
from actant.llm.providers.fake import FakeLLM, FakeResponse
from actant.runtime.temporal.activities import TemporalRuntimeActivities
from actant.runtime.temporal.types import (
    AdmitInput,
    RunTurnInput,
    StartRunInput,
    ExecuteInput,
    ResolveToolInput,
    DeferredToolResolution,
)


async def workspace_call(stores, approval, *, external=False):
    called = []

    @tool(approval="Proceed?" if approval else None)
    async def write(box: Sandbox) -> str:
        """Write to the workspace."""
        called.append(box.id)
        return "saved"

    provider = create_autospec(SandboxProvider, instance=True)
    live = SimpleNamespace(id="box", close=AsyncMock())
    provider.open.return_value = provider.attach.return_value = live
    registry = SandboxRegistry({"test": provider}, stores.sandboxes)
    model = FakeLLM([FakeResponse(tool_calls=[replace(_tool_call("write"), id="call")])])
    ctx = context(stores, model, [write], sandboxes=registry)
    definition = replace(
        await ctx.agent("a", "t"),
        sandbox=SandboxSpec(backend="test"),
        sandbox_access=SandboxAccess("writer"),
    )
    ctx.resolve_agent = AsyncMock(return_value=definition)
    acts = TemporalRuntimeActivities(ctx)
    if external:
        await registry.open("shared", SandboxSpec(backend="test"))
    await acts.runs.start_run(
        StartRunInput("a", "t", "run", 4, sandbox_id="shared" if external else None)
    )
    await acts.runs.run_turn(RunTurnInput("a", "t", "run", "turn", 1))
    return ctx, definition, acts, write, called


@pytest.mark.parametrize("approval", [True, False])
@pytest.mark.parametrize("fault", ["offer", "reload", "build", "projection", "none"])
async def test_policy_covers_effective_workspace_and_access(stores, monkeypatch, approval, fault):
    ctx, definition, acts, write, called = await workspace_call(stores, approval)
    if fault == "offer":
        ctx.resolve_agent = AsyncMock(
            return_value=replace(definition, sandbox=SandboxSpec(backend="test", network=True))
        )

    first = await acts.tools.admit_tool(AdmitInput("a", "t", "run", "call"))
    if fault == "offer":
        assert first.decision == "deny"
        assert await stores.sandboxes.get("t") is None
        return

    assert first.decision == ("await_human" if approval else "execute")
    if fault == "reload":
        ctx.resolve_agent = AsyncMock(return_value=replace(definition, sandbox_access=None))
    if fault in ("build", "projection"):
        original = acts.tools._call_context

        async def changed(*args, **kwargs):
            result = await original(*args, **kwargs)
            if fault == "build":
                object.__setattr__(definition, "sandbox_access", None)
            else:
                thread = await stores.threads.get("a", "t")
                await stores.threads.update(replace(thread, sandbox_id="other"))
            return result

        monkeypatch.setattr(acts.tools, "_call_context", changed)

    if approval:
        result = await acts.tools.resolve_tool(
            ResolveToolInput(
                "a", "t", "run", "call", DeferredToolResolution("call", approved=True)
            )
        )
    else:
        result = await acts.tools.execute_tool(ExecuteInput("a", "t", "run", "call"))
    assert result.status == ("completed" if fault == "none" else "failed")
    assert called == (["box"] if fault == "none" else [])
