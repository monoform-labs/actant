"""A provider key is stable, but a second attempt changes which worker can delegate."""

import asyncio
from dataclasses import replace
from unittest.mock import AsyncMock, Mock

import pytest
from temporalio.testing import ActivityEnvironment
from test_execution_race import setup
from worker_fixtures import wait

from actant import tool
from actant.runtime import AgentRuntime, lineage
from actant.runtime.temporal.types import ExecuteInput, DeferredToolResolution, ResolveToolInput
from actant.tools.base import current_call
from actant.tools.calls import ToolCallStatus


async def test_delayed_retry_safe_invocation_cannot_win_a_new_child_after_takeover(
    stores, monkeypatch
):
    ready = [asyncio.Event(), asyncio.Event()]
    release = asyncio.Event()
    attempts = []

    @tool(retry_safe=True)
    async def delegate() -> str:
        """Admit one task."""
        ctx = current_call()
        assert ctx
        attempts.append(ctx)
        ready[len(attempts) - 1].set()
        await wait(release)
        return "done"

    _, tools, _, record = await setup(stores, delegate, ToolCallStatus.RUNNING)
    runtime = AgentRuntime(client=Mock(), stores=stores)
    dispatch = AsyncMock(side_effect=lambda item: item)
    monkeypatch.setattr(runtime, "dispatch_message", dispatch)
    payload = ExecuteInput("a", "t", "run", record.id)
    tasks = [asyncio.create_task(tools.execute_tool(payload))]
    try:
        await wait(ready[0])
        other = ActivityEnvironment()
        other.info = replace(other.info, attempt=2)
        tasks.append(asyncio.create_task(other.run(tools.execute_tool, payload)))
        await wait(ready[1])
        stale, current = attempts
        assert stale.operation_id == current.operation_id
        with pytest.raises(lineage.LineageConflict):
            await runtime.delegate_message(stale, "b", "stale", "wrong", opening=True)
        with pytest.raises(KeyError):
            await stores.threads.get("b", "stale")
        saved = await runtime.delegate_message(current, "b", "current", "right", opening=True)
        dispatch.assert_awaited_once_with(saved)
    finally:
        release.set()
        await asyncio.gather(*tasks)
    assert await runtime.delegate_message(current, "b", "current", "right", opening=True) == saved


async def test_approved_invocation_can_delegate_using_its_actual_context(stores, monkeypatch):
    runtime = AgentRuntime(client=Mock(), stores=stores)
    dispatch = AsyncMock(side_effect=lambda item: item)
    monkeypatch.setattr(runtime, "dispatch_message", dispatch)

    @tool(approval="Create child?")
    async def delegate() -> str:
        """Admit one task."""
        ctx = current_call()
        assert ctx
        receipt = await runtime.delegate_message(ctx, "b", "approved", "work", opening=True)
        return receipt.request_id

    _, tools, _, record = await setup(stores, delegate, ToolCallStatus.WAITING)
    result = await tools.resolve_tool(
        ResolveToolInput(
            "a", "t", "run", record.id, DeferredToolResolution(record.id, approved=True)
        )
    )
    assert result.status == "completed"
    dispatch.assert_awaited_once()
