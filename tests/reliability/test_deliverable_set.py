"""No storage work before the whole output list can be represented by the sink."""

from unittest.mock import AsyncMock

import pytest
from test_execution_race import setup

from actant import tool
from actant.infra.sandbox.base import ArtifactRef
from actant.runtime.temporal.types import ExecuteInput
from actant.tools.base import CallContext, ToolResult
from actant.tools.calls import ToolCallStatus
from actant.tools.finish import FinishTool


@pytest.mark.parametrize(
    "paths",
    [
        None,
        False,
        {},
        0,
        "file.txt",
        ["good", 42],
        [""],
        ["a/"],
        ["/file.txt"],
        ["a/../b"],
        ["\x00"],
        ["same", "same"],
        ["a/result.txt", "b/result.txt"],
        ["a/result.txt", "b/other.txt"],
        [],
    ],
)
async def test_validate_all_names_before_opening_or_saving(stores, monkeypatch, paths):
    @tool
    async def report() -> ToolResult:
        """Report deliverables from a terminal tool."""
        return ToolResult.ok("ok", terminal=True, deliverables=paths)

    ctx, tools, _, record = await setup(stores, report, ToolCallStatus.RUNNING)
    sandbox, sink = AsyncMock(), AsyncMock()
    sandbox.read.return_value = b"bytes"
    sink.save.side_effect = lambda thread, name, data, mime: ArtifactRef(
        name, "mem://" + name, mime, len(data)
    )
    opening = AsyncMock(return_value=(sandbox, None))
    monkeypatch.setattr(ctx, "borrow_sandbox", opening)
    ctx.artifact_sink = sink
    result = await tools.execute_tool(ExecuteInput("a", "t", "run", record.id))
    count = 2 if paths == ["a/result.txt", "b/other.txt"] else 0
    valid = count > 0 or paths == []
    assert result.terminal == valid
    assert result.status == ("completed" if valid else "failed")
    assert sandbox.read.await_count == sink.save.await_count == count
    assert opening.await_count == int(count > 0)


@pytest.mark.parametrize(
    "params",
    [
        {},
        {"summary": 3},
        {"summary": "done", "extra": True},
        {"summary": "done", "paths": False},
        {"summary": "done", "paths": ""},
        {"summary": "ok", "paths": ["a/result", "b/result"]},
    ],
)
async def test_finish_requires_the_declared_output_shape(params):
    invocation = await FinishTool().build(params, CallContext("a", "t", "r", "c", "turn"))
    result = await invocation.execute()
    assert result.error and "terminal" not in result.metadata
