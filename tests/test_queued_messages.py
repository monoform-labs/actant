"""A message is a row from the moment it is sent; the workflow is only woken for it."""

from __future__ import annotations

import asyncio
from dataclasses import replace
from uuid import uuid4

import pytest

from actant.llm.providers.fake import FakeLLM, FakeResponse
from actant.runtime import AgentRuntime, TurnStart
from actant.runtime.stores import RuntimeStores
from actant.runtime.temporal.activities.context import ActivityContext
from actant.runtime.temporal.types import TemporalRuntimeConfig, ThreadInput
from actant.runtime.types.threads import RunStatus, ThreadLinks
from actant.settings import CompactionConfig
from runtime_fixtures import Host, static_agents
from test_workflow_thread import _AGENT, _THREAD, _agent


async def _texts(stores: RuntimeStores) -> list[object]:
    return [m.content for m in await stores.messages.list_for_thread(_AGENT, _THREAD)]


async def test_a_worker_wakes_a_thread_whose_sender_stopped_before_waking_it(host: Host) -> None:
    llm = FakeLLM([FakeResponse(text="answer")])
    config = TemporalRuntimeConfig(
        task_queue=uuid4().hex, workflow_id_prefix=uuid4().hex, attend_every_s=0.2
    )
    runtime = AgentRuntime(
        client=host.client,
        stores=host.stores,
        config=config,
        resolve_agent=static_agents({_AGENT: _agent(llm)}),
    )
    await host.stores.threads.get_or_create(
        _AGENT, _THREAD, ThreadLinks(task_queue=config.task_queue)
    )
    await host.stores.messages.enqueue(_AGENT, _THREAD, "hi")
    worker = asyncio.create_task(runtime.run_worker())
    async with asyncio.timeout(20):
        while await _texts(host.stores) != ["hi", "answer"]:
            await asyncio.sleep(0.05)
    await runtime.shutdown()
    await worker


@pytest.mark.parametrize("compacting", [False, True])
async def test_a_message_whose_run_was_refused_is_in_the_transcript(
    host: Host, compacting: bool
) -> None:
    async def refuse(turn: TurnStart) -> str | None:
        return "out of credit"

    compaction = CompactionConfig() if compacting else None
    agent = replace(_agent(FakeLLM([])), context_compaction=compaction)
    queue = await host.serve(
        ActivityContext(
            stores=host.stores,
            resolve_agent=static_agents({_AGENT: agent}),
            turn_gate=refuse,
        )
    )
    run = await host.run(queue, ThreadInput(_AGENT, _THREAD), "hi")
    assert run.status is RunStatus.EXHAUSTED and run.stop_reason == "out of credit"
    assert await _texts(host.stores) == ["hi"]
