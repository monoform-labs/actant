"""The sandbox used for a read must still be the authorized source at publication."""

from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import AsyncMock, create_autospec

import pytest
from test_execution_race import setup
from test_publication_race import saved

from actant import tool
from actant.infra.sandbox.base import Sandbox, SandboxSpec, SandboxProvider
from actant.infra.sandbox.registry import SandboxRegistry
from actant.runtime.temporal.types import ExecuteInput
from actant.tools.base import ToolResult
from actant.tools.calls import ToolCallStatus


@pytest.mark.parametrize("lazy", [True, False])
@pytest.mark.parametrize("when", ["during", "read", "between", "none"])
async def test_the_actual_source_survives_until_each_save(stores, lazy, when):
    async def replace_mapping():
        before = await stores.sandboxes.get("t")
        assert before
        assert await stores.sandboxes.exchange(before, replace(before, lease_id="next"))

    async def finish():
        if when == "during":
            if lazy:
                object.__setattr__(agent, "sandbox", SandboxSpec(backend="test", network=True))
            else:
                await replace_mapping()
        return ToolResult.ok("done", terminal=True, deliverables=["one.txt", "two.txt"])

    @tool
    async def direct(box: Sandbox) -> ToolResult:
        """Publish from the acquired workspace."""
        return await finish()

    @tool
    async def deferred() -> ToolResult:
        """Read the workspace at publication."""
        return await finish()

    ctx, tools, _, call = await setup(stores, deferred if lazy else direct, ToolCallStatus.RUNNING)
    agent = replace(await ctx.agent("a", "t"), sandbox=SandboxSpec(backend="test"))
    ctx.resolve_agent = AsyncMock(return_value=agent)
    provider = create_autospec(SandboxProvider, instance=True)
    live = SimpleNamespace(id="box", read=AsyncMock())
    provider.open.return_value = provider.attach.return_value = live
    ctx.sandboxes = SandboxRegistry({"test": provider}, stores.sandboxes)

    async def read(path):
        if when == "read" and path == "one.txt":
            await replace_mapping()
        return b"source"

    async def save(thread, name, data, mime):
        if when == "between" and name == "one.txt":
            await replace_mapping()
        return saved(thread, name, data, mime)

    live.read.side_effect = read
    sink = AsyncMock()
    sink.save.side_effect = save
    ctx.artifact_sink = sink
    outcome = await tools.execute_tool(ExecuteInput("a", "t", "run", call.id))
    assert outcome.terminal == (when == "none")
    assert live.read.await_count == {"during": 0, "read": 1, "between": 1, "none": 2}[when]
    assert sink.save.await_count == {"during": 0, "read": 0, "between": 1, "none": 2}[when]
    if when == "during" and lazy:
        provider.open.assert_not_awaited()
    if when == "between":
        row = await stores.tool_calls.get(call.id)
        assert row.result["metadata"]["effect"] == "unresolved"
