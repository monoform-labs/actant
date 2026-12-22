"""What a thread is owed survives whatever was going to do it."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from uuid import uuid4


from actant.runtime.types.threads import RunOutcome
from actant import tool
from actant.agents import AgentDefinition
from actant.llm.messages import Message, ToolCall, ToolCallFunction
from actant.llm.providers.fake import FakeLLM, FakeResponse
from actant.runtime import AgentRuntime
from actant.runtime.completion import RunCompletion
from actant.runtime.stores import RuntimeStores
from actant.runtime.temporal.types import TemporalRuntimeConfig
from actant.runtime.types.threads import RunStatus
from actant.tools import ToolRegistry
from actant.tools.calls import ToolCallRecord, ToolCallStatus
from runtime_fixtures import Host, static_agents

started = asyncio.Event()


@tool
async def wait_forever() -> str:
    """Wait."""
    started.set()
    await asyncio.Future()
    return "never"


@tool
async def read_binary() -> str:
    """Read a file that is not text."""
    return "a\0b\ud800"


def _call(id: str, name: str) -> ToolCall:
    return ToolCall(id=id, function=ToolCallFunction(name=name, arguments="{}"))


class _App:
    """A worker, and what its completion handler was told."""

    def __init__(self, host: Host, *responses: FakeResponse) -> None:
        self.told: list[RunCompletion] = []
        self.fail_first = False
        self.stores = host.stores
        agent = AgentDefinition(
            id="a",
            name="a",
            persona="p",
            llm=FakeLLM(list(responses)),
            tools=ToolRegistry([wait_forever, read_binary]),
        )
        self.runtime = AgentRuntime(
            client=host.client,
            stores=host.stores,
            resolve_agent=static_agents({"a": agent}),
            run_completion_handler=self._tell,
            config=TemporalRuntimeConfig(
                task_queue=uuid4().hex, workflow_id_prefix=uuid4().hex, attend_every_s=0.3
            ),
        )

    async def _tell(self, completion: RunCompletion) -> None:
        self.told.append(completion)
        if self.fail_first and len(self.told) == 1:
            await asyncio.Future()

    async def terminate(self) -> None:
        id = self.runtime._workflow_id("a", "t")
        await self.runtime.client.get_workflow_handle(id).terminate()

    async def settled(self) -> None:
        async with asyncio.timeout(20):
            while await self.stores.runs.unsettled("a", "t"):
                await asyncio.sleep(0.05)


async def _serving(app: _App) -> AsyncIterator[None]:
    worker = asyncio.create_task(app.runtime.run_worker())
    yield
    await app.runtime.shutdown()
    await worker


async def test_a_run_whose_workflow_was_ended_is_closed_and_its_parent_told(host: Host) -> None:
    started.clear()
    app = _App(host, FakeResponse(tool_calls=[_call("c", "wait_forever")]))
    async for _ in _serving(app):
        await app.runtime.send_message("a", "t", "go")
        await asyncio.wait_for(started.wait(), 20)
        await app.terminate()
        await app.settled()
        [run] = await host.stores.runs.list_for_thread("a", "t")
        assert run.status is RunStatus.FAILED and "ended first" in str(run.stop_reason)
        assert (await host.stores.tool_calls.get("c")).status is ToolCallStatus.FAILED
        roles = [m.role for m in await host.stores.messages.list_for_thread("a", "t")]
        assert roles == ["user", "assistant", "tool"]
        assert [(t.run_id, t.outcome) for t in app.told] == [(run.id, RunOutcome.FAILED)]


async def test_a_parent_is_told_though_the_workflow_ended_while_telling_it(host: Host) -> None:
    app = _App(host, FakeResponse(text="done"))
    app.fail_first = True
    async for _ in _serving(app):
        await app.runtime.send_message("a", "t", "go")
        async with asyncio.timeout(20):
            while not app.told:
                await asyncio.sleep(0.05)
        await app.terminate()
        await app.settled()
        assert [t.outcome for t in app.told] == [RunOutcome.COMPLETED] * 2
        assert app.told[0].run_id == app.told[1].run_id


async def test_a_provider_that_reuses_its_call_ids_and_a_tool_that_returns_bytes(
    host: Host,
) -> None:
    calls = [_call("call_0", "read_binary"), _call("call_0", "read_binary")]
    app = _App(
        host,
        FakeResponse(tool_calls=calls),
        FakeResponse(tool_calls=calls[:1]),
        FakeResponse(text="done"),
    )
    async for _ in _serving(app):
        await app.runtime.send_message("a", "t", "go")
        async with asyncio.timeout(20):
            while not app.told:
                await asyncio.sleep(0.05)
        await app.settled()
    [run] = await host.stores.runs.list_for_thread("a", "t")
    assert run.status is RunStatus.IDLE, run.stop_reason
    messages = await host.stores.messages.list_for_thread("a", "t")
    asked = [call.id for m in messages for call in m.tool_calls or []]
    answered = [m.tool_call_id for m in messages if m.role == "tool"]
    assert len(set(asked)) == 3 and sorted(asked) == sorted(map(str, answered))
    assert all(
        "\ufffd" in str(m.content) or "ufffd" in str(m.content)
        for m in messages
        if m.role == "tool"
    )


async def test_a_stored_result_holds_what_postgres_can(stores: RuntimeStores) -> None:
    await stores.runs.create("a", "t", run_id="r", max_turns=5)
    record = ToolCallRecord(
        id="c",
        group_id="g",
        run_id="r",
        agent_id="a",
        thread_id="t",
        turn_id="n",
        turn_index=1,
        name="x",
        args={},
    )
    answer = Message(role="assistant", tool_calls=[_call("c", "x")])
    await stores.runs.save_turn("r", "n", answer, [record])
    result = {"text": "a\0b", "ratio": float("nan")}
    await stores.tool_calls.update_status("c", ToolCallStatus.COMPLETED, result=result)
    assert (await stores.tool_calls.get("c")).result == {"text": "a\ufffdb", "ratio": "nan"}
    await stores.messages.append_user("a", "t", "half \ud800 pair")
    assert (await stores.messages.list_for_thread("a", "t"))[-1].content == "half \ufffd pair"
