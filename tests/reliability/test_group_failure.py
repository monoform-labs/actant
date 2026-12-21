"""An exhausted local-activity retry still needs a terminal run and paired results."""

import asyncio
from unittest.mock import AsyncMock

import pytest
from temporalio import activity
from temporalio.exceptions import ApplicationError
from temporalio.worker import Replayer
from test_workflow_thread import _tool_call
from worker_fixtures import context, worker

from actant import tool
from actant.llm.providers.fake import FakeLLM, FakeResponse
from actant.runtime.temporal.activities.tools import ToolActivities
from actant.runtime.temporal.types import ToolGroupInput
from actant.runtime.temporal.workflow import AgentThreadWorkflow


@pytest.mark.parametrize("failure", ["before", "after", "retry"])
async def test_a_group_activity_failure_closes_the_run_without_reinvocation(stores, failure):
    seen = []

    @tool
    async def place() -> str:
        """Place one order."""
        seen.append("ordered")
        return "submitted"

    call = _tool_call("place")
    model = FakeLLM([FakeResponse(tool_calls=[call]), FakeResponse(text="done")])
    hook = AsyncMock()
    ctx = context(stores, model, [place], run_completion_handler=hook)
    attempts = []

    @activity.defn(name="finalize_tool_group")
    async def finalize_tool_group(payload: ToolGroupInput) -> bool | None:
        attempts.append(activity.info().attempt)
        if failure != "before":
            result = await ToolActivities(ctx).finalize_tool_group(payload)
            if failure == "retry" and len(attempts) > 1:
                return result
        raise ApplicationError("lost group acknowledgement", non_retryable=failure != "retry")

    async with worker(ctx, replace=[finalize_tool_group]) as (_, send):
        handle = await send("go")
        assert await asyncio.wait_for(handle.result(), 12) == "stopped"
        await Replayer(workflows=[AgentThreadWorkflow]).replay_workflow(
            await handle.fetch_history()
        )
    assert attempts == ([1, 2] if failure == "retry" else [1])
    assert seen == ["ordered"]
    thread = await stores.threads.get("a", "t")
    assert thread.active_run_id is None
    hook.assert_awaited_once()
    assert hook.await_args and hook.await_args.args[0].outcome == (
        "completed" if failure == "retry" else "failed"
    )
    [reply] = [m for m in await stores.messages.list_for_thread("a", "t") if m.role == "tool"]
    assert reply.tool_call_id == call.id and "submitted" in str(reply.content)
