"""Single event path: immutable activity identity, structured results and isolation."""

import asyncio
from typing import cast
from unittest.mock import Mock
import pytest
from temporalio.client import Client
from examples.demo.server.app.events import EventBroker
from actant.agents import AgentDefinition
from actant.core import JSONObject
from actant.llm.providers.fake import FakeLLM, FakeResponse
from actant.runtime import AgentRuntime
from actant.runtime.events.runtime import RuntimeEvents
from actant.runtime.stores import RuntimeStores
from actant.runtime.types.threads import AgentThread
from actant.runtime.temporal.activities import RunActivities
from actant.runtime.temporal.activities.context import ActivityContext
from actant.runtime.temporal.types import RunTurnInput, StartRunInput
from actant.tools import ToolRegistry, ToolResult
from runtime_fixtures import static_agents


async def test_runtime_events_require_explicit_sink(stores: RuntimeStores) -> None:
    runtime = AgentRuntime(client=cast(Client, Mock()), stores=stores)
    thread = AgentThread(id="t", agent_id="a")
    broker = EventBroker()
    await runtime._context.events(thread).on_text_delta("ignored")
    assert not broker.events
    context = ActivityContext(stores=stores, event_sink=broker)
    first = context.events(thread, run_id="r1", turn_id="turn1", turn_index=1)
    second = context.events(thread, run_id="r2", turn_id="turn2", turn_index=2)
    await second.on_turn_start(2, "turn2")
    await first.on_text_delta("late first turn")
    await first.on_tool_result("call", ToolResult(output={"value": 1}, metadata={"artifacts": []}))
    events = broker.events["thread:t"]
    assert events[1]["data"] == {
        "agent_id": "a",
        "run_id": "r1",
        "turn_id": "turn1",
        "turn_uid": "turn1",
        "turn_index": 1,
        "delta": "late first turn",
    }
    data = events[2]["data"]
    assert isinstance(data, dict)
    assert data["result"] == {"result": {"value": 1}, "metadata": {"artifacts": []}}


@pytest.mark.parametrize("cancel", [False, True])
async def test_event_failure_is_observational_but_cancellation_propagates(
    stores: RuntimeStores, cancel: bool
) -> None:
    class Sink:
        async def publish(self, channel: str, event: JSONObject) -> None:
            if cancel:
                raise asyncio.CancelledError()
            raise RuntimeError("offline")

    context = ActivityContext(stores=stores, event_sink=Sink())
    event = context.events(AgentThread(id="t", agent_id="a"))
    if cancel:
        with pytest.raises(asyncio.CancelledError):
            await event.on_stream_reset()
    else:
        await event.on_stream_reset()
        await event.on_complete(True, "done", "done")


async def test_tool_event_retains_partial_output_with_error(stores: RuntimeStores) -> None:
    broker = EventBroker()
    context = ActivityContext(stores=stores, event_sink=broker)
    events = context.events(AgentThread(id="t", agent_id="a"))
    await events.on_tool_result("call", ToolResult(output={"partial": True}, error="interrupted"))
    data = broker.events["thread:t"][0]["data"]
    assert isinstance(data, dict)
    assert data["result"] == {"result": {"partial": True}, "error": "interrupted"}


async def test_streamed_text_is_sent_together_and_before_what_follows_it() -> None:
    broker = EventBroker()
    events = RuntimeEvents("t", broker, stream_interval_s=0.01)
    for part in ("a", "b"):
        await events.on_text_delta(part)
    await events.on_tool_call_args_delta("c1", "{")
    await events.on_tool_call_args_delta("c2", "[")
    await events.on_complete(True, "done", "")
    sent = [(e["type"], e["data"]) for e in broker.events["thread:t"]]
    assert sent[:3] == [
        ("text_delta", {"delta": "ab"}),
        ("tool_call_args_delta", {"tool_call_id": "c1", "delta": "{"}),
        ("tool_call_args_delta", {"tool_call_id": "c2", "delta": "["}),
    ]
    assert sent[3][0] == "complete"


async def test_streamed_text_is_sent_though_nothing_follows_it() -> None:
    broker = EventBroker()
    await RuntimeEvents("t", broker, stream_interval_s=0.01).on_text_delta("a")
    async with asyncio.timeout(5):
        while not broker.events:
            await asyncio.sleep(0.01)
    assert broker.events["thread:t"][0]["data"] == {"delta": "a"}


async def test_a_reset_drops_the_text_not_sent_yet() -> None:
    broker = EventBroker()
    events = RuntimeEvents("t", broker, stream_interval_s=0.01)
    await events.on_text_delta("a")
    await events.on_stream_reset()
    assert [e["type"] for e in broker.events["thread:t"]] == ["stream_reset"]


async def test_with_no_interval_each_fragment_is_an_event() -> None:
    broker = EventBroker()
    events = RuntimeEvents("t", broker)
    for part in ("a", "b"):
        await events.on_text_delta(part)
    assert [e["data"] for e in broker.events["thread:t"]] == [{"delta": "a"}, {"delta": "b"}]


@pytest.mark.parametrize(("interval", "expected"), [(0.0, ["a", "b"]), (60.0, ["ab"])])
async def test_an_agent_sets_how_often_its_text_is_sent(
    stores: RuntimeStores, interval: float, expected: list[str]
) -> None:
    agent = AgentDefinition(
        id="a",
        name="a",
        persona="",
        llm=FakeLLM([FakeResponse("ab", text_chunks=["a", "b"])]),
        tools=ToolRegistry([]),
        stream_interval_s=interval,
    )
    broker = EventBroker()
    runs = RunActivities(
        ActivityContext(
            stores=stores, event_sink=broker, resolve_agent=static_agents({"a": agent})
        )
    )
    await stores.messages.enqueue("a", "t", "go")
    await runs.start_run(StartRunInput("a", "t", "r"))
    await runs.run_turn(RunTurnInput("a", "t", "r", "n", 1, take_queued=True))
    sent = [e["data"] for e in broker.events["thread:t"] if e["type"] == "text_delta"]
    assert [data["delta"] for data in sent if isinstance(data, dict)] == expected
