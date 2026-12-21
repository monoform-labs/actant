"""An active worker must be visible before a configured short heartbeat timeout."""

import asyncio
from dataclasses import replace
from datetime import timedelta

from temporalio.testing import ActivityEnvironment
from test_workflow_thread import _tool_call
from worker_fixtures import context, worker

from actant import tool
from actant.infra.temporal import heartbeating
from actant.llm.providers.fake import FakeLLM, FakeResponse
from actant.runtime.temporal.types import ActivityTimeouts


async def test_pulse_tracks_the_actual_server_timeout_and_ends_with_its_activity():
    beats = []
    ready = asyncio.Event()
    env = ActivityEnvironment()
    env.info = replace(env.info, heartbeat_timeout=timedelta(seconds=0.15))

    def observe(*details):
        beats.append(details)
        if len(beats) >= 2:
            ready.set()

    env.on_heartbeat = observe

    async def hold():
        async with heartbeating():
            await asyncio.wait_for(ready.wait(), 1)

    await env.run(hold)
    count = len(beats)
    await asyncio.sleep(0.2)
    assert len(beats) == count


async def test_a_slow_healthy_tool_is_not_treated_as_a_lost_worker(stores):
    seen = []

    @tool(retry_safe=True)
    async def place() -> str:
        """Set the value."""
        seen.append(1)
        await asyncio.sleep(3.5)
        return "ok"

    call = _tool_call("place")
    model = FakeLLM([FakeResponse(tool_calls=[call]), FakeResponse(text="done")])
    async with worker(
        context(stores, model, [place]), ActivityTimeouts(tool_s=20, tool_heartbeat_s=1)
    ) as (_, send):
        handle = await send("start")
        assert await asyncio.wait_for(handle.result(), 20) == "stopped"
    saved = await stores.tool_calls.get(call.id)
    assert seen == [1] and saved.status == "completed"


async def test_a_slow_model_keeps_its_original_attempt(stores):
    class Model(FakeLLM):
        async def complete(self, *args, **kwargs):
            result = await super().complete(*args, **kwargs)
            await asyncio.sleep(2.5)
            return result

    model = Model([FakeResponse(text="done")] * 3)
    async with worker(context(stores, model), ActivityTimeouts(turn_s=20, turn_heartbeat_s=1)) as (
        _,
        send,
    ):
        assert await asyncio.wait_for((await send("go")).result(), 20) == "stopped"
    assert len(model.calls) == 1
