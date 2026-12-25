"""A deploy: a worker stopped in the middle of a service call leaves it to the next one."""

from __future__ import annotations

import asyncio
from uuid import uuid4

from actant.agents import AgentDefinition
from actant.infra.sandbox import Endpoint, RemoteRunner
from actant.infra.sandbox.host import Host as ServiceHost
from actant.llm.messages import ToolCall, ToolCallFunction
from actant.llm.providers.fake import FakeLLM, FakeResponse
from actant.runtime import AgentRuntime, TemporalRuntimeConfig
from actant.runtime.types.threads import RunStatus
from actant.settings import ActivityTimeouts
from actant.tools import ToolRegistry, tools
from runtime_fixtures import Host, static_agents


async def test_a_service_call_outlives_the_worker_that_made_it(host: Host) -> None:
    started, release = asyncio.Event(), asyncio.Event()
    effects: list[str] = []

    class Service:
        async def place(self) -> str:
            """Place."""
            effects.append("start")
            started.set()
            await release.wait()
            effects.append("end")
            return "placed"

    serving = ServiceHost({"s": Service})
    server = await asyncio.start_server(serving.connection, "127.0.0.1", 0)
    port = server.sockets[0].getsockname()[1]
    runner = RemoteRunner(Endpoint(f"http://127.0.0.1:{port}"), "s", "k")
    call = ToolCall(id="c", function=ToolCallFunction(name="place", arguments="{}"))
    agent = AgentDefinition(
        id="a",
        name="a",
        persona="p",
        llm=FakeLLM([FakeResponse(tool_calls=[call]), FakeResponse(text="done")]),
        tools=ToolRegistry(tools(Service, runner)),
        activity_timeouts=ActivityTimeouts(tool_heartbeat_s=3),
    )
    config = TemporalRuntimeConfig(task_queue=uuid4().hex)

    def worker() -> tuple[AgentRuntime, asyncio.Task[None]]:
        runtime = AgentRuntime(
            client=host.client,
            stores=host.stores,
            resolve_agent=static_agents({"a": agent}),
            config=config,
        )
        return runtime, asyncio.create_task(runtime.run_worker())

    old, stopping = worker()
    await old.send_message("a", "t", "go")
    await asyncio.wait_for(started.wait(), 20)
    await old.shutdown()
    await stopping
    new, running = worker()
    try:
        await asyncio.sleep(0.5)
        release.set()
        async with asyncio.timeout(30):
            while (await host.stores.runs.list_for_thread("a", "t"))[0].status is RunStatus.ACTIVE:
                await asyncio.sleep(0.05)
        assert effects == ["start", "end"]
        assert "placed" in str((await host.stores.tool_calls.get("c")).result)
    finally:
        await new.shutdown()
        await running
        await runner.close()
        server.close()
        for writer in list(serving.writers):
            writer.close()
