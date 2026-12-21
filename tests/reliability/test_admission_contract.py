"""Never apply yesterday's approval or classification to different call semantics."""

from dataclasses import replace
from unittest.mock import AsyncMock

import pytest

from test_admission_proof import requested
from test_tool_authority import request

from actant import tool
from actant.runtime.temporal.types import AdmitInput
from actant.tools import ToolRegistry
from actant.tools.admission import ToolDecision


def place_tool(seen, *, approval=None, default=1, retry=False, admission=None, resolve=None):
    @tool(approval=approval, retry_safe=retry, admission=admission, resolve=resolve)
    async def place(amount: int = default) -> str:
        """Make a change."""
        seen.append(amount)
        return "done"

    return place


@pytest.mark.parametrize("approval", [True, False])
@pytest.mark.parametrize(
    "change",
    ["policy", "defaults", "retry", "callback", "mutating_build", "last_await", "control"],
)
async def test_admission_reloads_require_the_same_contract(stores, approval, change, monkeypatch):
    seen = []
    prompt = "Place {amount}?" if approval else None
    original = place_tool(seen, approval=prompt)
    ctx, tools = await requested(stores, original)
    call = AdmitInput("a", "t", "r", "call")
    assert (await tools.admit_tool(call)).decision == ("await_human" if approval else "execute")
    agent = await ctx.agent("a", "t")
    changed = place_tool(
        seen,
        approval="Pay twice?" if change == "policy" else prompt,
        default=2 if change == "defaults" else 1,
        retry=change == "retry",
        admission=(lambda args: ToolDecision.deny("denied"))
        if change == "callback" and not approval
        else None,
        resolve=(lambda args, response: "other") if change == "callback" and approval else None,
    )
    ctx.resolve_agent = AsyncMock(return_value=replace(agent, tools=ToolRegistry([changed])))
    if change == "mutating_build":
        if approval:
            original_context = tools._call_context

            async def reload(*args, **kwargs):
                result = await original_context(*args, **kwargs)
                changed.approval = "Different approval"
                return result

            tools._call_context = reload
        else:
            build = changed.build

            async def reload_build(*args, **kwargs):
                result = await build(*args, **kwargs)
                changed.approval = "Now requires approval"
                return result

            changed.build = reload_build
    if change == "last_await":
        from actant.runtime import effects

        start = effects.begin

        async def reconfigure(*args, **kwargs):
            result = await start(*args, **kwargs)
            changed.approval = "Reconfigured"
            return result

        monkeypatch.setattr(effects, "begin", reconfigure)
    stage = "resolve" if approval else "execute"
    outcome = await getattr(tools, stage + "_tool")(request(stage))
    assert outcome.status == ("completed" if change == "control" else "failed")
    assert seen == ([1] if change == "control" else [])
    from actant.runtime import effects

    async with stores.thread_transaction("a", "t") as tx:
        effect = await effects.lookup(tx, "call")
        assert effect and effect.state == ("completed" if change == "control" else "failed")
