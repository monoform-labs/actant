"""The first result and its replay agree on success and deliverable ownership."""

from unittest.mock import AsyncMock

import pytest
from test_execution_race import setup

from actant import tool
from actant.infra.sandbox.base import ArtifactRef
from actant.infra.sandbox.protocol import CallResponse, Image, InlineSource
from actant.runtime.notifications import read_completion
from actant.runtime.temporal.activities.runs import RunActivities
from actant.runtime.temporal.types import ExecuteInput, FinalizeRunInput
from actant.tools.base import ToolResult
from actant.tools.calls import ToolCallStatus
from actant.tools.service import to_tool_result


@pytest.mark.parametrize("mode", ["failed", "empty", "malformed", "self_report", "ok"])
async def test_only_success_can_end_the_group_and_report_stored_deliverables(
    stores, monkeypatch, mode
):
    result = ToolResult.ok(
        "answer",
        terminal="false" if mode == "malformed" else True,
        deliverables=[] if mode == "self_report" else ["report.txt"],
        artifacts=[{"uri": "unverified"}],
    )
    if mode in ("failed", "empty"):
        result.error = "" if mode == "empty" else "did not finish"

    @tool
    async def report() -> ToolResult:
        """Report a terminal result."""
        return result

    ctx, tools, _, record = await setup(stores, report, ToolCallStatus.RUNNING)
    sink = AsyncMock()
    ref = ArtifactRef("report.txt", "mem://report", "text/plain", 4)
    sink.save.return_value = ref
    ctx.artifact_sink = sink
    sandbox = AsyncMock()
    sandbox.read.return_value = b"text"
    monkeypatch.setattr(ctx, "borrow_sandbox", AsyncMock(return_value=(sandbox, None)))
    payload = ExecuteInput("a", "t", "run", record.id)
    fresh = await tools.execute_tool(payload)
    assert fresh == await tools.execute_tool(payload)
    assert fresh.terminal == (mode in ("self_report", "ok"))
    assert sink.save.await_count == sandbox.read.await_count == int(mode == "ok")
    saved = await stores.tool_calls.get(record.id)
    assert isinstance(saved.result, dict)
    if mode in ("failed", "empty"):
        assert saved.status == "failed"
        assert saved.result["error"] == result.error
    assert "unverified" not in str(saved.result)
    assert result.metadata["artifacts"] == [{"uri": "unverified"}] and result.tool_call_id is None
    await RunActivities(ctx).finalize_run(FinalizeRunInput("a", "t", "run", "completed", 0))
    async with stores.thread_transaction("a", "t") as tx:
        event = await tx.receipts.get("completion", "run")
        assert event and read_completion(event).artifacts == (
            (ref.to_dict(),) if mode == "ok" else ()
        )


async def test_a_terminal_host_result_can_fail_while_storing_its_images():
    image = Image(name="photo.png", media_type="image/png", source=InlineSource(data_b64="YWJj"))
    result = await to_tool_result(
        CallResponse(terminal=True, images=[image]), thread_id="t", store=None, max_image_bytes=1
    )
    assert result.error and "terminal" not in result.metadata
