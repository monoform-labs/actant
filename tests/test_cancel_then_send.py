"""A run's end and its last turn never interleave, and a cancel stops one run only."""

from __future__ import annotations

import asyncio
from dataclasses import replace

import pytest

from actant.llm.providers.fake import FakeLLM, FakeResponse
from actant.llm.providers.openai import OpenAIProvider
from actant.runtime import AgentRuntime
from actant.runtime.stores import RuntimeStores
from actant.runtime.temporal.activities.context import ActivityContext
from actant.settings import ActivityTimeouts
from actant.runtime.temporal.types import TemporalRuntimeConfig
from actant.runtime.types.threads import RunStatus
from actant.tools import tool
from runtime_fixtures import Host, static_agents
from test_workflow_thread import _AGENT, _THREAD, _agent, _tool_call


async def _assert_every_call_is_answered(stores: RuntimeStores) -> None:
    wire = OpenAIProvider.convert_messages(await stores.messages.list_for_thread(_AGENT, _THREAD))
    calls = {item["call_id"] for item in wire if item["type"] == "function_call"}
    outputs = {item["call_id"] for item in wire if item["type"] == "function_call_output"}
    assert calls == outputs


@pytest.mark.parametrize("during", ["model", "tool"])
async def test_a_message_sent_after_a_cancel_runs_on_the_same_thread(
    host: Host, during: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The cancel stops the work in flight; the message sent right after it is answered, and a
    second, late cancel of the first run does not touch the run that answers."""
    # Work in flight hears of a cancel at its next heartbeat.
    monkeypatch.setattr("actant.infra.temporal.HEARTBEAT_EVERY_S", 0.2)
    working, stopped = asyncio.Event(), asyncio.Event()

    async def hang() -> None:
        working.set()
        try:
            await asyncio.Event().wait()
        finally:
            stopped.set()

    @tool
    async def slow() -> str:
        """Never returns."""
        await hang()
        return ""

    class Model(FakeLLM):
        async def complete(self, *args, **kwargs):  # type: ignore[no-untyped-def]
            if during == "model" and not working.is_set():
                await hang()
            return await super().complete(*args, **kwargs)

    replies = [FakeResponse(text="answer")]
    if during == "tool":
        replies.insert(0, FakeResponse(tool_calls=[_tool_call("slow")]))
    timeouts = ActivityTimeouts(tool_heartbeat_s=2, turn_heartbeat_s=2)
    agent = replace(_agent(Model(replies), tools=[slow]), activity_timeouts=timeouts)
    queue = await host.serve(
        ActivityContext(stores=host.stores, resolve_agent=static_agents({_AGENT: agent}))
    )
    config = TemporalRuntimeConfig(
        task_queue=queue,
        workflow_id_prefix=queue,
    )
    runtime = AgentRuntime(client=host.client, stores=host.stores, config=config)

    workflow_id = await runtime.send_message(_AGENT, _THREAD, "first")
    await asyncio.wait_for(working.wait(), 20)
    [first] = await host.stores.runs.list_for_thread(_AGENT, _THREAD)
    await runtime.cancel_thread(_AGENT, _THREAD, run_id=first.id)
    assert (await host.stores.runs.get(first.id)).status is RunStatus.CANCELLED
    await runtime.send_message(_AGENT, _THREAD, "second")
    await runtime.cancel_thread(_AGENT, _THREAD, run_id=first.id)

    await asyncio.wait_for(host.client.get_workflow_handle(workflow_id).result(), 30)
    runs = await host.stores.runs.list_for_thread(_AGENT, _THREAD)
    assert [run.status for run in runs] == [RunStatus.IDLE, RunStatus.CANCELLED]
    log = await host.stores.messages.list_for_thread(_AGENT, _THREAD)
    assert [m.content for m in log if m.role == "user"] == ["first", "second"]
    assert log[-1].content == "answer"
    await _assert_every_call_is_answered(host.stores)
    await asyncio.wait_for(stopped.wait(), 20)  # the work itself was stopped, not abandoned
