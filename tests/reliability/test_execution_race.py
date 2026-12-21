"""Overlap two workers at real execution, with a human gate and retries as controls."""

import asyncio
from dataclasses import replace
from unittest.mock import AsyncMock

import pytest
from temporalio.testing import ActivityEnvironment
from worker_fixtures import context, wait

from actant import tool
from actant.runtime import effects
from actant.runtime.temporal.activities import TemporalRuntimeActivities
from actant.runtime.temporal.types import ExecuteInput, ExecuteStatus, StartRunInput
from actant.tools.base import current_call
from actant.tools.calls import ToolCallRecord, ToolCallStatus


async def setup(stores, fn, status):
    sink = AsyncMock()
    ctx = context(stores, tools=[fn], event_sink=sink)
    acts = TemporalRuntimeActivities(ctx)
    await acts.runs.start_run(StartRunInput("a", "t", "run", 3))
    record = ToolCallRecord("call", "group", "run", "a", "t", "turn", 1, fn.name, {}, status)
    await stores.tool_calls.save(record)
    sink.reset_mock()
    return ctx, acts.tools, sink, record


@pytest.mark.parametrize("status", [ToolCallStatus.REQUESTED, ToolCallStatus.WAITING])
async def test_direct_execution_cannot_skip_admission_or_approval(stores, status):
    seen = []

    @tool
    async def place() -> str:
        """Submit an order."""
        seen.append("place")
        return "accepted"

    _, tools, sink, record = await setup(stores, place, status)
    outcome = await tools.execute_tool(ExecuteInput("a", "t", "run", record.id))
    assert outcome.status == ExecuteStatus.FAILED
    assert await stores.tool_calls.get(record.id) == record
    assert not seen
    sink.publish.assert_not_awaited()


async def test_duplicate_invocation_returns_the_saved_result(stores):
    entered, release = asyncio.Event(), asyncio.Event()
    seen = []

    @tool
    async def place() -> str:
        """Submit an order."""
        ctx = current_call()
        assert ctx
        seen.append(ctx.operation_id)
        entered.set()
        await wait(release)
        return "accepted"

    ctx, tools, sink, record = await setup(stores, place, ToolCallStatus.RUNNING)
    payload = ExecuteInput("a", "t", "run", record.id)
    first = asyncio.create_task(tools.execute_tool(payload))
    try:
        await wait(entered)
        assert (await tools.execute_tool(payload)).status == ExecuteStatus.PENDING
        assert (
            await tools.execute_tool(replace(payload, run_id="wrong"))
        ).status == ExecuteStatus.FAILED
    finally:
        release.set()
        outcome = await first
    assert outcome.status == ExecuteStatus.COMPLETED
    ctx.resolve_agent = None
    assert await tools.execute_tool(payload) == outcome
    assert seen == [effects.operation_id(record)]
    assert sink.publish.await_count == 1


@pytest.mark.parametrize("retry_safe", [False, True])
async def test_retry_before_old_invocation_returns(stores, retry_safe):
    entered, release = asyncio.Event(), asyncio.Event()
    seen = []

    @tool(retry_safe=retry_safe)
    async def place() -> str:
        """Submit an order."""
        ctx = current_call()
        assert ctx
        seen.append(ctx.operation_id)
        if len(seen) == 1:
            entered.set()
            await wait(release)
            return "old"
        return "new"

    _, tools, sink, record = await setup(stores, place, ToolCallStatus.RUNNING)
    payload = ExecuteInput("a", "t", "run", record.id)
    first = asyncio.create_task(tools.execute_tool(payload))
    try:
        await wait(entered)
        retry = ActivityEnvironment()
        retry.info = replace(retry.info, attempt=2)
        outcome = await retry.run(tools.execute_tool, payload)
    finally:
        release.set()
        old = await first
    assert old == outcome
    saved = await stores.tool_calls.get(record.id)
    assert isinstance(saved.result, dict)
    assert seen == [effects.operation_id(record)] * (2 if retry_safe else 1)
    if retry_safe:
        assert saved.result["result"] == "new" and sink.publish.await_count == 1
    else:
        assert saved.result["metadata"]["effect"] == "unresolved"
        assert saved.status == ToolCallStatus.FAILED


async def test_first_approval_claim_owns_the_callback(stores):
    from actant.runtime.temporal.types import DeferredToolResolution, ResolveToolInput

    entered, release = asyncio.Event(), asyncio.Event()
    seen = []

    @tool(approval="Submit?")
    async def place() -> str:
        """Submit an order."""
        ctx = current_call()
        assert ctx
        seen.append(ctx.operation_id)
        entered.set()
        await wait(release)
        return "accepted"

    _, tools, sink, record = await setup(stores, place, ToolCallStatus.WAITING)
    yes = DeferredToolResolution("call", approved=True)
    payload = ResolveToolInput("a", "t", "run", "call", yes)
    wrong = replace(payload, resolution=replace(yes, tool_call_id="other"))
    assert (await tools.resolve_tool(wrong)).status == ExecuteStatus.FAILED
    assert await stores.tool_calls.get(record.id) == record

    first = asyncio.create_task(tools.resolve_tool(payload))
    try:
        await wait(entered)
        for other in (yes, replace(yes, approved=False), None):
            duplicate = await tools.resolve_tool(replace(payload, resolution=other))
            assert duplicate.status == ExecuteStatus.PENDING
    finally:
        release.set()
        outcome = await first
    assert outcome.status == ExecuteStatus.COMPLETED
    assert await tools.resolve_tool(payload) == outcome
    assert seen == [effects.operation_id(record)]
    assert sink.publish.await_count == 1


async def test_resolution_cannot_terminalize_an_ordinary_tool(stores):
    from actant.runtime.temporal.types import ResolveToolInput

    @tool
    async def ordinary() -> str:
        """A tool that needs no decision."""
        return "done"

    _, tools, sink, record = await setup(stores, ordinary, ToolCallStatus.RUNNING)
    result = await tools.resolve_tool(ResolveToolInput("a", "t", "run", "call", None))
    assert result.status == ExecuteStatus.FAILED
    assert await stores.tool_calls.get(record.id) == record
    sink.publish.assert_not_awaited()
