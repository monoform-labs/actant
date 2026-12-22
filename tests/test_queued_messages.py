"""A message is a row from the moment it is sent; the workflow is only woken for it."""

from __future__ import annotations

import asyncio
from unittest.mock import AsyncMock
from uuid import uuid4

import pytest

from actant.llm.messages import Message
from actant.llm.providers.fake import FakeLLM, FakeResponse
from actant.runtime import AgentRuntime, TurnStart
from actant.runtime.stores import RuntimeStores
from actant.runtime.temporal.activities.context import ActivityContext
from actant.runtime.temporal.types import CompactionConfig, TemporalRuntimeConfig, ThreadInput
from actant.runtime.types.threads import RunStatus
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


async def test_a_worker_wakes_a_thread_whose_sender_stopped_before_waking_it(host: Host) -> None:
    llm = FakeLLM([FakeResponse(text="answer")])
    config = TemporalRuntimeConfig(
        task_queue=uuid4().hex, workflow_id_prefix=uuid4().hex, wake_unanswered_s=0.2
    )
    runtime = AgentRuntime(
        client=host.client,
        stores=host.stores,
        config=config,
        resolve_agent=static_agents({_AGENT: _agent(llm)}),
    )
    await host.stores.threads.get_or_create(_AGENT, _THREAD, task_queue=config.task_queue)
    await host.stores.messages.enqueue(_AGENT, _THREAD, "hi")
    worker = asyncio.create_task(runtime.run_worker())
    async with asyncio.timeout(20):
        while await _texts(host.stores) != ["hi", "answer"]:
            await asyncio.sleep(0.05)
    await runtime.shutdown()
    await worker


async def test_only_a_message_no_run_started_for_is_unanswered(stores: RuntimeStores) -> None:
    async def waiting(queue: str = "q") -> list[str]:
        return [t.id for t in await stores.threads.unanswered(queue, older_than_s=0)]

    await stores.threads.get_or_create(_AGENT, _THREAD, task_queue="q")
    assert await waiting() == []
    await stores.messages.enqueue(_AGENT, _THREAD, "hi")
    assert await waiting() == [_THREAD] and await waiting("another app's") == []
    assert await stores.threads.unanswered("q", older_than_s=60) == []
    # A run that was refused before it took the message is not started again and again.
    await stores.runs.create(_AGENT, _THREAD, run_id="r", max_turns=5)
    assert await waiting() == []
    await stores.runs.finish("r", RunStatus.FAILED)
    assert await waiting() == []


@pytest.mark.parametrize("ended", [RunStatus.IDLE, RunStatus.CANCELLED])
async def test_a_subagents_result_does_not_restart_a_cancelled_thread(
    stores: RuntimeStores, ended: RunStatus
) -> None:
    client = AsyncMock()
    runtime = AgentRuntime(client=client, stores=stores)
    await stores.runs.create(_AGENT, _THREAD, run_id="r", max_turns=5)
    await stores.runs.finish("r", ended)
    for _ in range(2):
        await runtime.send_message(_AGENT, _THREAD, "result", key="child", wake_cancelled=False)
    cancelled = ended is RunStatus.CANCELLED
    assert client.start_workflow.await_count == (0 if cancelled else 2)
    assert await _texts(stores) == (["result"] if cancelled else [])
    assert len(await stores.messages.queued(_AGENT, _THREAD)) == (0 if cancelled else 1)


async def test_saving_a_turn_moves_its_thread_to_the_top_of_the_list(
    stores: RuntimeStores,
) -> None:
    for thread_id in ("first", "second"):
        await stores.runs.create(_AGENT, thread_id, run_id=thread_id, max_turns=5)
    assert [t.id for t in await stores.threads.list_for_agent(_AGENT)] == ["second", "first"]
    await stores.runs.save_turn("first", "turn", Message(role="assistant", content="hi"), [])
    assert [t.id for t in await stores.threads.list_for_agent(_AGENT)] == ["first", "second"]


@pytest.mark.parametrize("compacting", [False, True])
async def test_a_message_whose_run_was_refused_is_in_the_transcript(
    host: Host, compacting: bool
) -> None:
    async def refuse(turn: TurnStart) -> str | None:
        return "out of credit"

    queue = await host.serve(
        ActivityContext(
            stores=host.stores,
            resolve_agent=static_agents({_AGENT: _agent(FakeLLM([]))}),
            turn_gate=refuse,
        )
    )
    compaction = CompactionConfig() if compacting else None
    run = await host.run(queue, ThreadInput(_AGENT, _THREAD, context_compaction=compaction), "hi")
    assert run.status is RunStatus.EXHAUSTED and run.stop_reason == "out of credit"
    assert await _texts(host.stores) == ["hi"]


async def test_a_run_that_ends_leaves_later_messages_for_the_next(stores: RuntimeStores) -> None:
    await stores.messages.enqueue(_AGENT, _THREAD, "first")
    await stores.runs.create_for_queued(_AGENT, _THREAD, run_id="r", max_turns=5)
    await stores.messages.enqueue(_AGENT, _THREAD, "second")
    await stores.runs.finish("r", RunStatus.FAILED)
    assert await _texts(stores) == ["first"]
    assert [m.content for m in await stores.messages.queued(_AGENT, _THREAD)] == ["second"]
