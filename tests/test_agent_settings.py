"""How an agent runs is its own definition's, read by the worker, whoever starts its thread."""

from __future__ import annotations

import asyncio
from dataclasses import replace
from uuid import uuid4

import pytest
from temporalio.api.enums.v1 import EventType
from temporalio.client import WorkflowHandle

from actant import tool
from actant.agents import AgentDefinition
from actant.llm.messages import ToolCall, ToolCallFunction
from actant.llm.providers.fake import FakeLLM, FakeResponse
from actant.runtime import AgentRuntime
from actant.runtime.stores import RuntimeStores
from actant.runtime.temporal.activities.context import ActivityContext
from actant.runtime.temporal.types import TemporalRuntimeConfig, ThreadInput
from actant.runtime.types.threads import RunStatus, ThreadLinks
from actant.settings import ActivityTimeouts, CompactionConfig
from actant.tools import ToolRegistry
from runtime_fixtures import Host, static_agents

T = "t"


def _agent(id: str, stores: RuntimeStores, *replies: str) -> AgentDefinition:
    """Its first turn, near the context limit, calls a tool that is sent a message meanwhile."""

    @tool
    async def work() -> str:
        """Work, while someone writes."""
        await stores.messages.enqueue(id, T, "meanwhile")
        return "worked"

    call = ToolCall(id=f"call-{id}", function=ToolCallFunction(name="work", arguments="{}"))
    first = FakeResponse(tool_calls=[call], input_tokens=9_500, output_tokens=10)
    llm = FakeLLM([first, *(FakeResponse(text=r) for r in replies)], context_window_tokens=10_000)
    return AgentDefinition(id=id, name=id, persona="p", llm=llm, tools=ToolRegistry([work]))


async def _limits(handle: WorkflowHandle[object, object]) -> dict[str, set[tuple[int, int]]]:
    """Each activity's time limit and heartbeat limit, in seconds, as they were scheduled."""
    limits: dict[str, set[tuple[int, int]]] = {}
    for event in (await handle.fetch_history()).events:
        if event.event_type == EventType.EVENT_TYPE_ACTIVITY_TASK_SCHEDULED:
            asked = event.activity_task_scheduled_event_attributes
            limits.setdefault(asked.activity_type.name, set()).add(
                (asked.start_to_close_timeout.seconds, asked.heartbeat_timeout.seconds)
            )
    return limits


@pytest.mark.parametrize("started_by", ["a sender", "the recovery scan"])
async def test_each_agent_on_a_queue_runs_with_its_own_settings(
    host: Host, started_by: str
) -> None:
    stores = host.stores
    tuned = replace(
        _agent("tuned", stores, "SUMMARY", "done"),
        interleave_inbox=True,
        context_compaction=CompactionConfig(),
        activity_timeouts=ActivityTimeouts(
            turn_s=301, compact_s=302, tool_s=1900, tool_heartbeat_s=95, turn_heartbeat_s=96
        ),
    )
    plain = _agent("plain", stores, "done", "done again")
    config = TemporalRuntimeConfig(
        task_queue=uuid4().hex, workflow_id_prefix=uuid4().hex, attend_every_s=0.2
    )
    sender = AgentRuntime(client=host.client, stores=stores, config=config)
    for id in ("tuned", "plain"):
        if started_by == "a sender":
            await sender.send_message(id, T, "go")
        else:  # its sender stopped before waking it
            await stores.messages.enqueue(id, T, "go", links=ThreadLinks(config.task_queue))

    runtime = AgentRuntime(
        client=host.client,
        stores=stores,
        config=config,
        resolve_agent=static_agents({"tuned": tuned, "plain": plain}),
    )
    worker = asyncio.create_task(runtime.run_worker())
    async with asyncio.timeout(20):
        while [len(await stores.runs.list_for_thread(id, T)) for id in ("tuned", "plain")] != [
            1,
            2,
        ]:
            await asyncio.sleep(0.05)
    handles = {
        id: host.client.get_workflow_handle(runtime.workflow_id(id, T))
        for id in ("tuned", "plain")
    }
    await asyncio.wait_for(asyncio.gather(*(h.result() for h in handles.values())), 20)
    await runtime.shutdown()
    await worker

    assert await _limits(handles["tuned"]) == {
        "run_turn": {(301, 96)},
        "compact_context": {(302, 96)},
        "admit_tool": {(600, 95)},
        "execute_tool": {(1900, 95)},
    }
    assert await _limits(handles["plain"]) == {
        "run_turn": {(600, 120)},
        "admit_tool": {(600, 120)},
        "execute_tool": {(600, 120)},
    }
    # The message sent mid-run joined the tuned agent's one run, and opened the other's second.
    assert len(await stores.runs.list_for_thread("tuned", T)) == 1
    kinds = [m.kind for m in await stores.messages.list_for_thread("tuned", T)]
    assert kinds.count("compaction") == 1
    kinds = [m.kind for m in await stores.messages.list_for_thread("plain", T)]
    assert kinds.count("compaction") == 0


async def test_a_run_keeps_the_settings_it_opened_with(host: Host) -> None:
    """The app fails to resolve the agent as its thread starts, and changes it mid-run."""
    first = _agent("a", host.stores, "done", "done again")
    asked = 0

    async def resolve(agent_id: str, thread_id: str) -> AgentDefinition:
        nonlocal asked
        asked += 1
        if asked == 1:
            raise ConnectionError("the app's database is away")
        turn_s = 301 if asked == 2 else 302
        return replace(
            first, activity_timeouts=ActivityTimeouts(turn_s=turn_s), max_turns_per_thread=2
        )

    queue = await host.serve(ActivityContext(stores=host.stores, resolve_agent=resolve))
    await host.run(queue, ThreadInput("a", T), "go")
    turns = [r.turn_count for r in await host.stores.runs.list_for_thread("a", T)]
    assert turns == [1, 2]
    handle = host.client.get_workflow_handle(f"{queue}-{T}")
    scheduled = [
        event.activity_task_scheduled_event_attributes
        for event in (await handle.fetch_history()).events
        if event.event_type == EventType.EVENT_TYPE_ACTIVITY_TASK_SCHEDULED
    ]
    seconds = [
        a.start_to_close_timeout.seconds for a in scheduled if a.activity_type.name == "run_turn"
    ]
    assert seconds == [301, 301, 302]  # the second run opened after the change


async def test_an_agent_that_cannot_be_resolved_has_one_failed_run_that_says_why(
    host: Host,
) -> None:
    async def resolve(agent_id: str, thread_id: str) -> AgentDefinition:
        raise ValueError("broken definition")

    queue = await host.serve(ActivityContext(stores=host.stores, resolve_agent=resolve))
    await host.run(queue, ThreadInput("a", T), "go")
    [run] = await host.stores.runs.list_for_thread("a", T)
    assert run.status is RunStatus.FAILED and run.stop_reason == "broken definition"


def test_activity_timeouts_must_be_positive() -> None:
    with pytest.raises(ValueError):
        ActivityTimeouts(tool_s=0)
