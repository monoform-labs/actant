"""A resolver reload can narrow permissions while a tool group is in flight."""

from dataclasses import replace
from unittest.mock import AsyncMock, patch

import pytest
from test_execution_race import setup

from actant import tool
from actant.runtime.temporal.types import (
    AdmitDecision,
    AdmitInput,
    DeferredToolResolution,
    ExecuteInput,
    ExecuteStatus,
    ResolveToolInput,
)
from actant.tools.calls import ToolCallStatus


@pytest.mark.parametrize("step", ["admit", "execute", "resolve"])
@pytest.mark.parametrize("allow", [False, True])
async def test_current_policy_applies_before_build_or_callback(stores, step, allow):
    seen = []

    @tool(approval="Submit?" if step == "resolve" else None)
    async def place() -> str:
        """Submit a change."""
        seen.append("place")
        return "ok"

    ctx, tools, _, record = await setup(stores, place, ToolCallStatus.REQUESTED)
    agent = await ctx.agent("a", "t")
    admission = AdmitInput("a", "t", "run", record.id)
    if step != "admit":
        first = await tools.admit_tool(admission)
        assert first.decision == (
            AdmitDecision.AWAIT_HUMAN if step == "resolve" else AdmitDecision.EXECUTE
        )
    policy = {"place"} if allow else {"other"}
    ctx.resolve_agent = AsyncMock(return_value=replace(agent, tool_allowlist=policy))
    with patch.object(place, "build", wraps=place.build) as build:
        if step == "admit":
            result = await tools.admit_tool(admission)
            assert result.decision == (AdmitDecision.EXECUTE if allow else AdmitDecision.DENY)
        else:
            if step == "execute":
                outcome = await tools.execute_tool(ExecuteInput("a", "t", "run", record.id))
            else:
                approved = DeferredToolResolution(record.id, approved=True)
                outcome = await tools.resolve_tool(
                    ResolveToolInput("a", "t", "run", record.id, approved)
                )
            assert outcome.status == (ExecuteStatus.COMPLETED if allow else ExecuteStatus.FAILED)
        if not allow:
            build.assert_not_awaited()
            stored = await stores.tool_calls.get(record.id)
            assert stored.status in {ToolCallStatus.BLOCKED, ToolCallStatus.FAILED}
            assert stored.result
    assert seen == (["place"] if allow and step != "admit" else [])
