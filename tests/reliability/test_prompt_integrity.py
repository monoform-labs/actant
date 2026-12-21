"""Ambiguous or non-durable requests must never be admitted."""

from typing import Any
from unittest.mock import AsyncMock

import pytest
from test_admission_proof import requested

from actant import tool
from actant.runtime.temporal.types import (
    AdmitInput,
    ExecuteInput,
    ResolveToolInput,
    DeferredToolResolution,
)
from actant.tools.admission import ToolDecision, ToolDecisionKind, ToolWaitRequest


@pytest.mark.parametrize(
    "kind",
    [
        "mismatch",
        "mixed",
        "empty",
        "nul",
        "surrogate",
        "nontext",
        "kind",
        "payload",
        "keys",
        "number",
        "error",
        "broken",
        "denial",
        "good",
    ],
)
async def test_decision_can_be_read_back_with_one_prompt_and_no_conflicts(stores, kind):
    seen = []
    request = ToolWaitRequest("approval", "Approve?", {"amount": 5})

    def decision(args):
        invalid: Any = 42
        if kind == "error":
            raise ValueError("internal-error")
        if kind == "broken":
            raise ValueError("internal-error\0")
        return {
            "mismatch": ToolDecision(ToolDecisionKind.AWAIT_HUMAN, "Decline?", request),
            "mixed": ToolDecision(ToolDecisionKind.EXECUTE, "Approve?", request),
            "empty": ToolDecision.await_human(ToolWaitRequest("x", " ")),
            "nul": ToolDecision.await_human(ToolWaitRequest("x", "x\0y")),
            "surrogate": ToolDecision.await_human(ToolWaitRequest("x", "x\ud800")),
            "nontext": ToolDecision.await_human(ToolWaitRequest("x", invalid)),
            "kind": ToolDecision.await_human(ToolWaitRequest("", "prompt")),
            "payload": ToolDecision.await_human(ToolWaitRequest("x", "prompt", invalid)),
            "keys": ToolDecision.await_human(ToolWaitRequest("x", "prompt", {invalid: "test"})),
            "number": ToolDecision.await_human(
                ToolWaitRequest("x", "prompt", {"cost": float("inf")})
            ),
            "denial": ToolDecision.deny("bad\0text"),
            "good": ToolDecision.await_human(request),
        }[kind]

    @tool(admission=decision)
    async def place() -> str:
        """Send one request."""
        seen.append(True)
        return "sent"

    _, tools = await requested(stores, place)
    payload = AdmitInput("a", "t", "r", "call")
    first = await tools.admit_tool(payload)
    assert first == await tools.admit_tool(payload)
    current = await stores.tool_calls.get("call")
    if kind == "good":
        assert first.decision == "await_human"
        assert current.wait_request == request.to_dict() and current.prompt == request.prompt
    else:
        assert first.decision == "deny" and current.status == "blocked"
        assert "admission_error" in str(current.result)
        assert "internal-error" not in str(current.result)
        assert current.wait_request is None and current.prompt is None
        assert (await tools.execute_tool(ExecuteInput("a", "t", "r", "call"))).status == "failed"
    assert not seen


@pytest.mark.parametrize("stage", ["admit", "build", "resolve", "execute"])
async def test_bad_setup_exception_cannot_leave_a_live_call(stores, stage):
    @tool(approval="Proceed?" if stage == "resolve" else None)
    async def place() -> str:
        """Run an operation."""
        return "done"

    ctx, tools = await requested(stores, place)
    payload = AdmitInput("a", "t", "r", "call")
    if stage != "admit":
        await tools.admit_tool(payload)
    failure = AsyncMock(side_effect=ValueError("internal-error\0"))
    if stage == "build":
        place.build = failure
    else:
        ctx.resolve_agent = failure
    if stage == "admit":
        assert (await tools.admit_tool(payload)).decision == "deny"
    elif stage == "resolve":
        assert (
            await tools.resolve_tool(
                ResolveToolInput(
                    "a", "t", "r", "call", DeferredToolResolution("call", approved=True)
                )
            )
        ).status == "failed"
    else:
        assert (await tools.execute_tool(ExecuteInput("a", "t", "r", "call"))).status == "failed"
    current = await stores.tool_calls.get("call")
    assert current.status in ("failed", "blocked") and "internal-error" not in str(current.result)
