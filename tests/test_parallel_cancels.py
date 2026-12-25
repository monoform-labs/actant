"""Many threads' groups at once, each thread cancelled at some moment and then sent another
message: whatever the moment, every call is answered once and the next run goes on."""

from __future__ import annotations

import asyncio
import os
import random
import time
from uuid import uuid4

import pytest

from actant import AgentDefinition, tool
from actant.runtime import AgentRuntime, TemporalRuntimeConfig
from actant.runtime.types.threads import RunStatus
from actant.tools import ToolRegistry
from actant.tools.calls import TERMINAL
from killed_worker import AGENT, CALLS, TURNS, Model
from runtime_fixtures import Host, static_agents

_THREADS = 16


@pytest.mark.parametrize("seed", [int(os.environ.get("CANCEL_SEED", "1"))])
async def test_a_cancel_at_any_moment_leaves_every_call_answered_once(
    host: Host, seed: int
) -> None:
    moments = random.Random(seed)
    running, most = 0, 0
    overlap = asyncio.Event()

    async def work(n: str) -> str:
        nonlocal running, most
        running += 1
        most = max(most, running)
        try:
            # Hold the first wave until a second group's calls have joined it.
            # Short sleeps alone can finish before a busy runner schedules them.
            if running > CALLS:
                overlap.set()
            await overlap.wait()
            await asyncio.sleep(random.uniform(0.0, 0.2))
        finally:
            running -= 1
        return n

    @tool
    async def once(n: str) -> str:
        """Work a little."""
        return await work(n)

    @tool(retry_safe=True)
    async def again(n: str) -> str:
        """Work a little."""
        return await work(n)

    agent = AgentDefinition(
        id=AGENT, name="a", persona="p", llm=Model(), tools=ToolRegistry([once, again])
    )
    runtime = AgentRuntime(
        client=host.client,
        stores=host.stores,
        config=TemporalRuntimeConfig(task_queue=uuid4().hex),
        resolve_agent=static_agents({AGENT: agent}),
    )
    worker = asyncio.create_task(runtime.run_worker())

    async def one(thread: str, moment: float) -> None:
        await runtime.send_message(AGENT, thread, "go")
        await overlap.wait()  # Start the random delays during work, after worker startup.
        await asyncio.sleep(moment)
        await runtime.cancel_thread(AGENT, thread)
        workflow_id = await runtime.send_message(AGENT, thread, "go on")
        await host.client.get_workflow_handle(workflow_id).result()

    try:
        threads = [f"t{i}" for i in range(_THREADS)]
        work_on = (one(t, moments.uniform(0, 2.5)) for t in threads)
        # Bound a hang across all 576 calls on a shared CI runner. The next test
        # measures the latency of a single group without competing threads.
        await asyncio.wait_for(asyncio.gather(*work_on), 90)
        cancelled = [await _check(host, thread) for thread in threads]
        assert sum(cancelled) > _THREADS // 2  # the moments fell inside runs
        assert most > CALLS  # groups of different threads overlapped too
    finally:
        await runtime.shutdown()
        await worker


async def _check(host: Host, thread: str) -> bool:
    runs = await host.stores.runs.list_for_thread(AGENT, thread)
    assert runs[0].status is RunStatus.IDLE  # the newest: the message after the cancel
    assert all(run.status in (RunStatus.IDLE, RunStatus.CANCELLED) for run in runs)
    messages = await host.stores.messages.list_for_thread(AGENT, thread)
    asked = [call.id for m in messages for call in m.tool_calls or []]
    assert len(asked) == len(set(asked)) == CALLS * TURNS
    assert sorted(str(m.tool_call_id) for m in messages if m.role == "tool") == sorted(asked)
    for run in runs:
        assert all(c.status in TERMINAL for c in await host.stores.tool_calls.get_by_run(run.id))
    assert messages[-1].content == "done"
    return runs[-1].status is RunStatus.CANCELLED


async def test_a_large_group_takes_as_long_as_its_slowest_call(host: Host) -> None:
    @tool
    async def once(n: str) -> str:
        """Take half a second."""
        await asyncio.sleep(0.5)
        return n

    once_only = AgentDefinition(
        id=AGENT, name="a", persona="p", llm=Model(), tools=ToolRegistry([once])
    )
    runtime = AgentRuntime(
        client=host.client,
        stores=host.stores,
        config=TemporalRuntimeConfig(task_queue=uuid4().hex),
        resolve_agent=static_agents({AGENT: once_only}),
    )
    worker = asyncio.create_task(runtime.run_worker())
    try:
        started = time.monotonic()
        workflow_id = await runtime.send_message(AGENT, "t", "go")
        await asyncio.wait_for(host.client.get_workflow_handle(workflow_id).result(), 30)
        # One after another each turn would take three seconds.
        assert time.monotonic() - started < TURNS * 3 * 0.8
    finally:
        await runtime.shutdown()
        await worker
