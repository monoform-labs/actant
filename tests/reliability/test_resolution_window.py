"""An unrelated signal cannot pre-approve a future group with the same ID."""

import asyncio

import pytest
from temporalio.worker import Replayer
from test_workflow_thread import _tool_call
from worker_fixtures import context, worker, wait

from actant import tool
from actant.llm.providers.fake import FakeLLM, FakeResponse
from actant.runtime.temporal.types import DeferredToolResolution
from actant.runtime.temporal.workflow import AgentThreadWorkflow


@pytest.mark.parametrize("approved", [True, False])
@pytest.mark.parametrize("raw", [True, False])
async def test_accept_only_current_group_resolutions_even_during_prompt_publication(
    stores, raw, approved
):
    seen = []

    @tool(approval="Submit?")
    async def place() -> str:
        """Submit a change."""
        seen.append("placed")
        return "submitted"

    building, answering, prompt, release = [asyncio.Event() for _ in range(4)]

    class Model(FakeLLM):
        async def complete(self, *args, **kwargs):
            result = await super().complete(*args, **kwargs)
            if len(self.calls) == 1:
                building.set()
                await wait(answering)
            return result

    class Observer:
        async def publish(self, channel, event):
            if event["type"] == "tool_waiting":
                prompt.set()
                await wait(release)

    call = _tool_call("place")
    model = Model([FakeResponse(tool_calls=[call]), FakeResponse(text="done")])
    ctx = context(stores, model, [place], event_sink=Observer())
    async with worker(ctx, external_resolution_timeout_seconds=4) as (runtime, send):
        handle = await send("go")
        try:
            await wait(building)
            await handle.signal(
                AgentThreadWorkflow.resolve_tool,
                DeferredToolResolution(call.id, approved=not approved),
            )
            answering.set()
            await wait(prompt)
            if raw:
                await handle.signal(
                    AgentThreadWorkflow.resolve_tool,
                    DeferredToolResolution(call.id, approved=approved),
                )
            else:
                await runtime.resolve_tool_call("a", "t", call.id, approved=approved)
        finally:
            answering.set()
            release.set()
        assert await asyncio.wait_for(handle.result(), 12) == "stopped"
        await Replayer(workflows=[AgentThreadWorkflow]).replay_workflow(
            await handle.fetch_history()
        )
    assert seen == (["placed"] if approved else [])
    saved = await stores.tool_calls.get(call.id)
    assert saved.status == ("completed" if approved else "failed")
