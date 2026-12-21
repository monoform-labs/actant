"""A human decision can run a tool. A worker must also heartbeat that path."""

import asyncio

from temporalio import activity
from temporalio.worker import Replayer
from test_workflow_thread import _tool_call
from worker_fixtures import context, worker

from actant import tool
from actant.llm.providers.fake import FakeLLM, FakeResponse
from actant.runtime.temporal.types import ActivityTimeouts
from actant.runtime.temporal.workflow import AgentThreadWorkflow


async def test_approval_and_slow_admission_have_a_heartbeat_budget_on_the_server(stores):
    stages = []
    prompted = asyncio.Event()

    async def hold():
        info = activity.info()
        stages.append(
            (
                info.activity_type,
                info.heartbeat_timeout.total_seconds() if info.heartbeat_timeout else None,
            )
        )
        await asyncio.sleep(2.2)

    async def prompt(args):
        await hold()
        return "Submit?"

    @tool(approval=prompt)
    async def place() -> str:
        """Submit a change."""
        await hold()
        return "submitted"

    class Listener:
        async def publish(self, channel, event):
            if event["type"] == "tool_waiting":
                prompted.set()

    call = _tool_call("place")
    llm = FakeLLM([FakeResponse(tool_calls=[call]), FakeResponse(text="done")])
    ctx = context(stores, llm, [place], event_sink=Listener())
    async with worker(
        ctx, ActivityTimeouts(tool_s=20, tool_heartbeat_s=1), external_resolution_timeout_seconds=7
    ) as (runtime, send):
        handle = await send("submit")
        await asyncio.wait_for(prompted.wait(), 12)
        await runtime.resolve_tool_call("a", "t", call.id, approved=True)
        assert await asyncio.wait_for(handle.result(), 14) == "stopped"
        await Replayer(workflows=[AgentThreadWorkflow]).replay_workflow(
            await handle.fetch_history()
        )
    assert stages == [("admit_tool", 1), ("resolve_tool", 1)]
    assert (await stores.tool_calls.get(call.id)).status == "completed"
