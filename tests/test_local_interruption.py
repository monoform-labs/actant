"""A local task owns only its own run and releases it when cancelled."""

import asyncio

import pytest
from runtime_fixtures import static_agents
from test_workflow_thread import _agent, _tool_call

from actant import tool
from actant.llm.providers.fake import FakeLLM, FakeResponse
from actant.runtime.completion import RunCompletion
from actant.runtime.local import LocalThreadRuntime
from actant.runtime.stores import RuntimeStores
from actant.runtime.temporal.activities import ActivityContext
from actant.runtime.temporal.types import InboundMessage, RunOutcome, ThreadInput
from actant.runtime.types.threads import RunStatus, ThreadStatus


@pytest.mark.parametrize("boundary", ["model", "tool"])
async def test_interrupted_task_releases_its_run_but_a_competitor_cannot(
    runtime_stores: RuntimeStores, boundary: str
) -> None:
    entered = asyncio.Event()
    outcomes: list[str] = []

    @tool
    async def pause() -> str:
        """Wait for cancellation."""
        entered.set()
        await asyncio.Future()
        return "unreachable"

    async def completed(completion: RunCompletion) -> None:
        outcomes.append(completion.outcome)

    class Blocking(FakeLLM):
        async def complete(self, *args, **kwargs):
            response = await super().complete(*args, **kwargs)
            if boundary == "model" and len(self.calls) == 1:
                entered.set()
                await asyncio.Future()
            return response

    call = _tool_call("pause")
    model = Blocking([FakeResponse(tool_calls=[call]), FakeResponse(text="answer")])
    agent = _agent(model, [pause])
    ctx = ActivityContext(
        stores=runtime_stores,
        resolve_agent=static_agents({agent.id: agent}),
        run_completion_handler=completed,
    )
    payload = ThreadInput(agent.id, "t", 5)
    local = LocalThreadRuntime(ctx)
    task = asyncio.create_task(local.run(payload, [InboundMessage("first")]))
    try:
        await asyncio.wait_for(entered.wait(), 5)
        for competitor in (local, LocalThreadRuntime(ctx)):
            denied = await competitor.run(payload, [InboundMessage("collision")])
            assert (
                denied.outcome == RunOutcome.FAILED
                and denied.stop_reason == "another run is active"
            )
        [original] = await runtime_stores.runs.list_for_thread(agent.id, "t")
        assert original.status == RunStatus.ACTIVE and not outcomes
    finally:
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(task, 5)
    assert outcomes == ["cancelled"]
    thread = await runtime_stores.threads.get(agent.id, "t")
    assert thread.status == ThreadStatus.CANCELLED and thread.active_run_id is None
    assert (await runtime_stores.runs.get(original.id)).status == RunStatus.CANCELLED
    assert not await runtime_stores.tool_calls.get_open_for_thread(agent.id, "t")
    next_run = await LocalThreadRuntime(ctx).run(payload, [InboundMessage("next")])
    assert next_run.outcome == RunOutcome.COMPLETED and outcomes == ["cancelled", "completed"]
    messages = await runtime_stores.messages.list_for_thread(agent.id, "t")
    assert [m.content for m in messages if m.role == "user"] == ["first", "next"]
    assert [m.tool_call_id for m in messages if m.role == "tool"] == (
        [call.id] if boundary == "tool" else []
    )


async def test_cancellation_in_completed_callback_preserves_the_success(
    runtime_stores: RuntimeStores,
) -> None:
    entered = asyncio.Event()
    outcomes: list[str] = []

    async def completed(completion: RunCompletion) -> None:
        outcomes.append(completion.outcome)
        entered.set()
        await asyncio.Future()

    agent = _agent(FakeLLM([FakeResponse(text="done")]))
    ctx = ActivityContext(
        stores=runtime_stores,
        resolve_agent=static_agents({agent.id: agent}),
        run_completion_handler=completed,
    )
    task = asyncio.create_task(LocalThreadRuntime(ctx).run(ThreadInput(agent.id, "t", 2)))
    try:
        await asyncio.wait_for(entered.wait(), 5)
    finally:
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(task, 5)
    assert outcomes == ["completed"]
    [run] = await runtime_stores.runs.list_for_thread(agent.id, "t")
    assert run.status == RunStatus.IDLE
    assert (await runtime_stores.threads.get(agent.id, "t")).status == ThreadStatus.IDLE
