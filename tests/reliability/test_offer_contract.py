"""A deployment cannot relax the offered tool's conditions before admission."""

from dataclasses import replace
from unittest.mock import AsyncMock
import pytest
from test_admission_contract import place_tool
from test_admission_proof import requested
from test_tool_authority import request

from actant.runtime.temporal.types import AdmitInput
from actant.tools import ToolRegistry


@pytest.mark.parametrize("change", ["policy", "default", "retry", "reloaded"])
async def test_reload_while_model_was_thinking_requires_fresh_request(stores, change):
    seen = []
    original = place_tool(seen, approval="Submit {amount}?")
    ctx, tools = await requested(stores, original)
    changed = place_tool(
        seen,
        approval=None if change == "policy" else "Submit {amount}?",
        default=2 if change == "default" else 1,
        retry=change == "retry",
    )
    agent = await ctx.agent("a", "t")
    ctx.resolve_agent = AsyncMock(return_value=replace(agent, tools=ToolRegistry([changed])))
    outcome = await tools.admit_tool(AdmitInput("a", "t", "r", "call"))
    if outcome.decision != "deny":
        stage = "execute" if outcome.decision == "execute" else "resolve"
        await getattr(tools, stage + "_tool")(request(stage))
    assert seen == ([1] if change == "reloaded" else [])
    assert outcome.decision == ("await_human" if change == "reloaded" else "deny")
