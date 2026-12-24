"""Subagents through the real runtime: Temporal, Postgres and a local sandbox."""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from pathlib import Path
from uuid import uuid4

import pytest
from temporalio.client import Client

from actant.agents import AgentDefinition
from actant.core import JSONObject, new_id
from actant.infra.sandbox import LocalSandboxProvider, Sandbox, SandboxSpec
from actant.infra.sandbox.registry import SandboxRegistry
from actant.llm.messages import Message, ToolCall, ToolCallFunction
from actant.llm.providers.fake import FakeLLM, FakeResponse
from actant.runtime import AgentRuntime, TemporalRuntimeConfig
from actant.runtime.stores import RuntimeStores
from actant.runtime.subagents import ThreadSubagents
from actant.runtime.types.threads import AgentThread, RunStatus, ThreadStatus
from actant.tools import CallContext, Subagent, Tool, ToolRegistry, subagent_tools, tool
from actant.tools.base import SubagentState, SubagentThreads
from actant.tools.subagents import check_subagent
from runtime_fixtures import static_agents

PARENT, CHILD = "parent", "helper"
T = "chat"


def _call(name: str, **args: str) -> FakeResponse:
    call = ToolCall(new_id("tc"), ToolCallFunction(name=name, arguments=json.dumps(args)))
    return FakeResponse(tool_calls=[call])


def _agent(
    id: str, answers: list[FakeResponse], tools: list[Tool], sandbox: SandboxSpec | None = None
) -> AgentDefinition:
    return AgentDefinition(
        id=id,
        name=id,
        persona="",
        llm=FakeLLM(responses=answers),
        tools=ToolRegistry(tools),
        sandbox=sandbox,
    )


@asynccontextmanager
async def _running(
    client: Client, stores: RuntimeStores, agents: list[AgentDefinition]
) -> AsyncIterator[AgentRuntime]:
    runtime = AgentRuntime(
        client=client,
        stores=stores,
        config=TemporalRuntimeConfig(task_queue=uuid4().hex, workflow_id_prefix=uuid4().hex),
        resolve_agent=static_agents({agent.id: agent for agent in agents}),
        sandboxes=SandboxRegistry({"local": LocalSandboxProvider()}, stores.sandboxes),
    )
    worker = asyncio.create_task(runtime.run_worker())
    try:
        yield runtime
    finally:
        await runtime.shutdown()
        await worker


@pytest.fixture
async def client(temporal_address: str) -> Client:
    return await Client.connect(temporal_address)


async def _until(true: Callable[[], Awaitable[bool]]) -> None:
    async with asyncio.timeout(30):
        while not await true():
            await asyncio.sleep(0.05)


async def _said(stores: RuntimeStores, agent: str, thread: str) -> list[Message]:
    return await stores.messages.list_for_thread(agent, thread)


async def _child(stores: RuntimeStores) -> AgentThread:
    [child] = await stores.threads.list_children(T)
    return child


async def _results(stores: RuntimeStores, name: str) -> list[object]:
    runs = await stores.runs.list_for_thread(PARENT, T)
    calls = [call for run in runs for call in await stores.tool_calls.get_by_run(run.id)]
    return [call.result for call in calls if call.name == name]


async def test_a_finished_subagent_wakes_its_parent_once_with_what_it_said(
    client: Client, stores: RuntimeStores
) -> None:
    tools = subagent_tools([Subagent(CHILD, "helps")])
    parent = _agent(
        PARENT,
        [
            _call("task", subagent=CHILD, message="count"),
            FakeResponse("waiting"),
            FakeResponse("so, three"),
        ],
        tools,
    )
    async with _running(client, stores, [parent, _agent(CHILD, [FakeResponse("three")], [])]) as r:
        await r.send_message(PARENT, T, "go")

        async def answered() -> bool:
            return any(m.content == "so, three" for m in await _said(stores, PARENT, T))

        await _until(answered)
    child = await _child(stores)
    [run] = await stores.runs.list_for_thread(CHILD, child.id)
    run_of_parent = (await stores.runs.list_for_thread(PARENT, T))[-1].id
    [report] = [m for m in await _said(stores, PARENT, T) if m.tag == f"subagent_run:{run.id}"]
    assert isinstance(report.content, str)
    assert json.loads(report.content.split("```json\n")[1].removesuffix("\n```")) == {
        "subagent": CHILD,
        "thread_id": child.id,
        "status": "completed",
        "reason": None,
        "summary": "three",
        "files": [],
    }
    [call] = [c for c in await stores.tool_calls.get_by_run(run_of_parent) if c.name == "task"]
    mine = ThreadSubagents(r, call, await stores.threads.get(PARENT, T), None)
    assert await check_subagent(child.id, _ctx(subagents=mine)) == {
        "thread_id": child.id,
        "status": "idle",
        "turn_count": 1,
        "latest": "three",
    }


@tool
async def write_file(path: str, sandbox: Sandbox) -> str:
    """Write a file."""
    await sandbox.write(path, b"x")
    return path


async def test_a_subagent_that_shares_the_sandbox_works_in_its_parents(
    client: Client, stores: RuntimeStores, tmp_path: Path
) -> None:
    seen: list[CallContext] = []

    @tool
    async def look(sandbox: Sandbox, ctx: CallContext) -> str:
        """Read the parent's file."""
        seen.append(ctx)
        return (await sandbox.read("from-parent")).decode()

    parent = _agent(
        PARENT,
        [
            _call("write_file", path="from-parent"),
            _call("task", subagent=CHILD, message="look"),
            FakeResponse("ok"),
            FakeResponse("done"),
        ],
        [write_file, *subagent_tools([Subagent(CHILD, "helps", shares_sandbox=True)])],
        SandboxSpec(backend="local", mount=str(tmp_path)),
    )
    child = _agent(CHILD, [_call("look"), FakeResponse("read it")], [look])
    async with _running(client, stores, [parent, child]) as r:
        await r.send_message(PARENT, T, "go")

        async def read() -> bool:
            return bool(seen)

        await _until(read)
    thread = await _child(stores)
    folder = f"agents/{thread.id}"
    assert thread.sandbox_id == T
    assert seen[0].sandbox_access and seen[0].sandbox_access.writable == (folder,)
    assert folder in str((await _said(stores, CHILD, thread.id))[0].content)
    assert (tmp_path / T / folder).is_dir()


async def test_a_parent_supervises_only_its_own_subagents(
    client: Client, stores: RuntimeStores
) -> None:
    await stores.threads.get_or_create(CHILD, "someone elses")
    tools = subagent_tools([Subagent(CHILD, "helps")])
    parent = _agent(PARENT, [_call("stop_subagent", thread_id="someone elses")], tools)
    async with _running(client, stores, [parent]) as r:
        await r.send_message(PARENT, T, "go")

        async def tried() -> bool:
            return any(await _results(stores, "stop_subagent"))

        await _until(tried)
    [result] = await _results(stores, "stop_subagent")
    assert "no subagent of yours" in str(result)
    assert (await stores.threads.get(CHILD, "someone elses")).status is ThreadStatus.IDLE


async def test_a_stopped_subagent_sends_no_report(client: Client, stores: RuntimeStores) -> None:
    started, held = asyncio.Event(), asyncio.Event()

    @tool
    async def wait_here() -> str:
        """Wait."""
        started.set()
        await held.wait()
        return "never"

    tools = subagent_tools([Subagent(CHILD, "helps")])
    parent = _agent(
        PARENT, [_call("task", subagent=CHILD, message="wait"), FakeResponse("ok")], tools
    )
    async with _running(
        client, stores, [parent, _agent(CHILD, [_call("wait_here")], [wait_here])]
    ) as r:
        await r.send_message(PARENT, T, "go")
        await asyncio.wait_for(started.wait(), 30)
        child = await _child(stores)
        await r.cancel_thread(CHILD, child.id)

        async def settled() -> bool:
            return not await stores.runs.unsettled(CHILD, child.id)

        await _until(settled)
    [run] = await stores.runs.list_for_thread(CHILD, child.id)
    assert run.status is RunStatus.CANCELLED
    said = [*await _said(stores, PARENT, T), *await stores.messages.queued(PARENT, T)]
    assert not [m for m in said if (m.tag or "").startswith("subagent_run:")]


def _ctx(
    parent_thread_id: str | None = None, subagents: SubagentThreads | None = None
) -> CallContext:
    return CallContext(
        PARENT, T, "r", "c", "n", parent_thread_id=parent_thread_id, subagents=subagents
    )


@pytest.mark.parametrize(
    ("args", "ctx", "why"),
    [
        ({"subagent": CHILD, "message": "go"}, _ctx(parent_thread_id="p"), "cannot start"),
        ({"subagent": "nobody", "message": "go"}, _ctx(), "unknown subagent"),
        ({"subagent": CHILD, "message": " "}, _ctx(), "`message` is required"),
    ],
)
async def test_task_refuses(args: JSONObject, ctx: CallContext, why: str) -> None:
    task = subagent_tools([Subagent(CHILD, "helps")])[0]
    with pytest.raises(ValueError, match=why):
        await task.build(args, ctx)


async def test_the_app_records_a_subagent_before_it_starts() -> None:
    order: list[object] = []

    class Threads:
        def new_id(self) -> str:
            return "new"

        async def start(
            self, agent_id: str, thread_id: str, message: str, *, shares_sandbox: bool
        ) -> None:
            order.append(("start", agent_id, thread_id, message))

        async def check(self, thread_id: str) -> SubagentState:
            raise NotImplementedError

        async def send(self, thread_id: str, message: str) -> None:
            raise NotImplementedError

        async def stop(self, thread_id: str) -> None:
            raise NotImplementedError

    async def register(name: str, thread_id: str, ctx: CallContext) -> str:
        order.append(("register", name, thread_id, ctx.thread_id))
        return f"{name}:{thread_id}"

    task = subagent_tools([Subagent(CHILD, "helps")], register)[0]
    invocation = await task.build({"subagent": CHILD, "message": "go"}, _ctx(subagents=Threads()))
    result = await invocation.execute()
    assert order == [("register", CHILD, "new", T), ("start", f"{CHILD}:new", "new", "go")]
    assert isinstance(result.output, dict) and result.output["sub_thread_id"] == "new"
