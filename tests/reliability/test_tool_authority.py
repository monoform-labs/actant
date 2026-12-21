"""A stored call name is insufficient to run an activity on another route."""

from dataclasses import replace
from unittest.mock import AsyncMock

import pytest
from temporalio.testing import ActivityEnvironment
from test_turn_authority import displace
from worker_fixtures import context

from actant import tool
from actant.runtime.temporal.activities import TemporalRuntimeActivities
from actant.runtime.temporal.types import (
    AdmitInput,
    ExecuteInput,
    ResolveToolInput,
    DeferredToolResolution,
    StartRunInput,
)
from actant.tools.calls import ToolCallRecord, ToolCallStatus


def request(stage):
    args = ("a", "t", "r", "call")
    if stage == "admit":
        return AdmitInput(*args)
    if stage == "execute":
        return ExecuteInput(*args)
    return ResolveToolInput(*args, DeferredToolResolution("call", approved=True))


def status(stage):
    return {
        "admit": ToolCallStatus.REQUESTED,
        "execute": ToolCallStatus.RUNNING,
        "resolve": ToolCallStatus.WAITING,
    }[stage]


@pytest.mark.parametrize("stage", ["admit", "execute", "resolve"])
@pytest.mark.parametrize(
    "change",
    [
        "workflow_id",
        "workflow_run_id",
        "namespace",
        "task_queue",
        "local",
        "worker_to_local",
        "original",
        "head",
        "control",
    ],
)
async def test_new_tool_work_requires_its_own_execution(stores, stage, change):
    seen = []

    @tool(approval="Confirm" if stage == "resolve" else None)
    async def place() -> str:
        """Run an operation."""
        seen.append("submitted")
        return "ok"

    sink = AsyncMock()
    ctx = context(stores, tools=[place], event_sink=sink)
    acts = TemporalRuntimeActivities(ctx)
    owner = ActivityEnvironment()
    worker = ActivityEnvironment()
    worker.info = replace(
        owner.info, activity_type=stage + "_tool", workflow_type="AgentThreadWorkflow"
    )
    start = StartRunInput("a", "t", "r", 3)
    if change == "worker_to_local":
        await acts.runs.start_run(start)
    else:
        await owner.run(acts.runs.start_run, start)
    call = ToolCallRecord("call", "group", "r", "a", "t", "turn", 1, "place", {}, status(stage))
    await stores.tool_calls.save(call)
    if change in {"head", "original"}:
        await displace(stores, current=change == "head")
    if change in {"workflow_id", "workflow_run_id", "namespace", "task_queue"}:
        worker.info = replace(worker.info, **{change: "stale"})
    resolve = AsyncMock(wraps=ctx.resolve_agent)
    ctx.resolve_agent = resolve
    sink.reset_mock()
    activity = getattr(acts.tools, stage + "_tool")
    if change == "local":
        await activity(request(stage))
    else:
        await worker.run(activity, request(stage))
    saved = await stores.tool_calls.get(call.id)
    if change == "control":
        assert saved.status == ("running" if stage == "admit" else "completed")
        assert seen == ([] if stage == "admit" else ["submitted"])
    else:
        assert not seen
        assert saved == call
        resolve.assert_not_awaited()
        sink.publish.assert_not_awaited()
        async with stores.thread_transaction("a", "t") as tx:
            assert not await tx.receipts.get("effect", "call")
