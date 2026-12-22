"""A message is a row from the moment it is sent; the workflow is only woken for it."""

from __future__ import annotations

import asyncio
from unittest.mock import AsyncMock

import pytest

from actant.llm.providers.fake import FakeLLM, FakeResponse
from actant.runtime import AgentRuntime
from actant.runtime.stores import RuntimeStores
from actant.runtime.temporal.activities.context import ActivityContext
from actant.runtime.temporal.types import TemporalRuntimeConfig
from runtime_fixtures import Host, static_agents
from test_workflow_thread import _AGENT, _THREAD, _agent


async def _texts(stores: RuntimeStores) -> list[object]:
    return [m.content for m in await stores.messages.list_for_thread(_AGENT, _THREAD)]


async def test_a_queued_message_is_in_no_transcript_until_it_is_taken(
    stores: RuntimeStores,
) -> None:
    messages = stores.messages
    await messages.enqueue(_AGENT, _THREAD, "first")
    await messages.enqueue(_AGENT, _THREAD, "second")
    await messages.append_user(_AGENT, _THREAD, "already there")
    assert await _texts(stores) == ["already there"]
    assert [m.content for m in await messages.list_for_model(_AGENT, _THREAD)] == ["already there"]

    await stores.runs.create(_AGENT, _THREAD, run_id="r", max_turns=5)
    queued = await messages.queued(_AGENT, _THREAD)
    await messages.take(queued, run_id="r", turn_id="t1")
    await messages.take(queued, run_id="r", turn_id="t2")  # a turn run again
    assert await _texts(stores) == ["already there", "first", "second"]
    assert len(await messages.list_for_turn(_AGENT, _THREAD, "t1")) == 2
    assert await messages.queued(_AGENT, _THREAD) == []


async def test_a_key_is_one_message_per_thread_even_after_it_was_taken(
    stores: RuntimeStores,
) -> None:
    messages = stores.messages
    await asyncio.gather(*(messages.enqueue(_AGENT, _THREAD, "report", key="k") for _ in range(5)))
    await stores.runs.create(_AGENT, _THREAD, run_id="r", max_turns=5)
    await messages.take(await messages.queued(_AGENT, _THREAD), run_id="r", turn_id="t")
    await messages.enqueue(_AGENT, _THREAD, "report", key="k")
    await messages.enqueue(_AGENT, "another thread", "report", key="k")
    assert await _texts(stores) == ["report"]
    assert await messages.queued(_AGENT, _THREAD) == []
    assert len(await messages.queued(_AGENT, "another thread")) == 1


async def test_a_send_that_failed_to_wake_the_thread_can_be_made_again(host: Host) -> None:
    llm = FakeLLM([FakeResponse(text="answer"), FakeResponse(text="never")])
    queue = await host.serve(
        ActivityContext(stores=host.stores, resolve_agent=static_agents({_AGENT: _agent(llm)}))
    )
    config = TemporalRuntimeConfig(task_queue=queue, workflow_id_prefix=queue)
    unreachable = AsyncMock()
    unreachable.start_workflow.side_effect = ConnectionError("no Temporal")
    with pytest.raises(ConnectionError):
        await AgentRuntime(client=unreachable, stores=host.stores, config=config).send_message(
            _AGENT, _THREAD, "hi", key="k"
        )

    runtime = AgentRuntime(client=host.client, stores=host.stores, config=config)
    for _ in range(2):
        workflow_id = await runtime.send_message(_AGENT, _THREAD, "hi", key="k")
        await asyncio.wait_for(host.client.get_workflow_handle(workflow_id).result(), 20)
    assert await _texts(host.stores) == ["hi", "answer"]
    assert len(await host.stores.runs.list_for_thread(_AGENT, _THREAD)) == 1
