"""Stored outcomes must survive a JSON round trip independent of the application."""

from typing import Any
from unittest.mock import AsyncMock

import pytest
from test_execution_race import setup
from test_publication_race import saved, check_unknown

from actant import tool
from actant.runtime import effects
from actant.runtime.temporal.types import DeferredToolResolution, ExecuteInput, ResolveToolInput
from actant.tools.base import ToolResult
from actant.tools.calls import ToolCallStatus


def malformed(which: str) -> Any:
    if which == "raised":
        raise ValueError("private-handler-message\0")
    loop = []
    loop.append(loop)
    sample: dict[str, Any] = {
        "bytes": b"xxx",
        "nonfinite": float("nan"),
        "surrogate": "\ud800",
        "nul": "private-handler-message\0",
        "keys": {5: 1, "5": 2},
        "loop": loop,
    }
    response: Any = ToolResult.ok(
        sample.get(which, "valid"), terminal=True, deliverables=["file.txt"]
    )
    if which == "error":
        response.error = 42
    elif which == "metadata":
        response.metadata = None
    elif which == "block":
        response.content_blocks = [
            {"type": "image_url", "url": "external", "media_type": "image/png"}
        ]
    elif which == "summary":
        response.content_blocks = [
            dict(
                type="compaction",
                summary="hide",
                reason="tool",
                kept=[],
                tokens_before=0,
                tokens_after=0,
                images_before=0,
                images_after=0,
            )
        ]
    return response


@pytest.mark.parametrize(
    "which",
    [
        "bytes",
        "nonfinite",
        "surrogate",
        "nul",
        "keys",
        "loop",
        "error",
        "metadata",
        "block",
        "summary",
        "raised",
    ],
)
@pytest.mark.parametrize("approval", [True, False])
async def test_fail_before_a_bad_value_enters_history_or_reaches_the_sink(
    stores, monkeypatch, which, approval
):
    @tool(approval="Proceed?" if approval else None)
    async def act() -> ToolResult:
        """Send the report."""
        return malformed(which)

    ctx, tools, _, record = await setup(
        stores, act, ToolCallStatus.WAITING if approval else ToolCallStatus.RUNNING
    )
    sandbox, sink = AsyncMock(), AsyncMock()
    sandbox.read.return_value = b"bytes"
    sink.save.side_effect = saved
    monkeypatch.setattr(ctx, "borrow_sandbox", AsyncMock(return_value=(sandbox, None)))
    ctx.artifact_sink = sink
    if approval:
        decision = DeferredToolResolution(record.id, approved=True)
        payload = ResolveToolInput("a", "t", "run", record.id, decision)
        result = await tools.resolve_tool(payload)
        replay = await tools.resolve_tool(payload)
    else:
        result = await tools.execute_tool(ExecuteInput("a", "t", "run", record.id))
        replay = await tools.execute_tool(ExecuteInput("a", "t", "run", record.id))
    assert result == replay and result.status == "failed" and not result.terminal
    sink.save.assert_not_awaited()
    sandbox.read.assert_not_awaited()
    await check_unknown(stores, record)
    current = await stores.tool_calls.get(record.id)
    assert "private-handler-message" not in str(current.result)


@pytest.mark.parametrize("success", [True, False])
async def test_tool_does_not_control_effect_identity_or_later_mutations(
    stores, monkeypatch, success
):
    original = ToolResult.ok(
        {"before": True},
        terminal=True,
        deliverables=["file.txt"],
        effect="unresolved",
        operation_id="foreign",
        custom={"value": 1},
    )
    if not success:
        original.error = "declined"

    @tool
    async def act() -> ToolResult:
        """Submit one result."""
        return original

    ctx, tools, _, record = await setup(stores, act, ToolCallStatus.RUNNING)
    sandbox, sink = AsyncMock(), AsyncMock()

    async def read(*args):
        assert isinstance(original.output, dict)
        original.output["after"] = True
        custom = original.metadata["custom"]
        assert isinstance(custom, dict)
        custom["value"] = 2
        return b"value"

    sandbox.read.side_effect = read
    sink.save.side_effect = saved
    monkeypatch.setattr(ctx, "borrow_sandbox", AsyncMock(return_value=(sandbox, None)))
    ctx.artifact_sink = sink
    outcome = await tools.execute_tool(ExecuteInput("a", "t", "run", record.id))
    assert outcome.terminal == success
    assert original.metadata["operation_id"] == "foreign"
    current = await stores.tool_calls.get(record.id)
    metadata = current.result["metadata"]
    assert "operation_id" not in metadata and "effect" not in metadata
    assert metadata["custom"] == {"value": 1}
    if success:
        assert current.result["result"] == {"before": True}
    async with stores.thread_transaction("a", "t") as tx:
        assert not await effects.unresolved(tx, "run")
