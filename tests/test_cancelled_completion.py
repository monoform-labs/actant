"""Cancellation is a terminal outcome, including when an awaited activity wraps it."""

import asyncio
from unittest.mock import AsyncMock

import pytest
from runtime_fixtures import running_runtime, static_agents
from temporalio.client import WorkflowFailureError
from temporalio.exceptions import CancelledError
from temporalio.worker import Replayer
from test_workflow_thread import _agent

from actant.llm.providers.fake import FakeLLM, FakeResponse
from actant.runtime.cancellation import record_cancelled
from actant.runtime.completion import RunCompletion
from actant.runtime.stores import RuntimeStores
from actant.runtime.temporal.activities import ActivityContext
from actant.runtime.temporal.activities.runs import RunActivities
from actant.runtime.temporal.types import FinalizeRunInput, StartRunInput
from actant.runtime.temporal.workflow import AgentThreadWorkflow
from actant.runtime.types.threads import RunStatus, ThreadStatus


@pytest.mark.parametrize("boundary", ["model", "callback"])
async def test_server_cancellation_repairs_children_and_preserves_committed_outcome(
    runtime_stores: RuntimeStores, boundary: str
) -> None:
    entered, release = asyncio.Event(), asyncio.Event()
    completed: list[RunCompletion] = []
    children, sandboxes = AsyncMock(), AsyncMock()

    async def block() -> None:
        entered.set()
        await asyncio.wait_for(release.wait(), 20)

    async def handler(completion: RunCompletion) -> None:
        completed.append(completion)
        if boundary == "callback" and completion.succeeded:
            await block()

    class Paused(FakeLLM):
        async def complete(self, *args, **kwargs):
            if boundary == "model":
                await block()
            return await super().complete(*args, **kwargs)

    agent = _agent(Paused([FakeResponse(text="done")]))
    ctx = ActivityContext(
        stores=runtime_stores,
        resolve_agent=static_agents({agent.id: agent}),
        run_completion_handler=handler,
        cancel_children=children,
        sandboxes=sandboxes,
    )
    async with running_runtime(ctx) as runtime:
        workflow_id = await runtime.send_message(agent.id, "t", "go")
        handle = runtime.client.get_workflow_handle(workflow_id)
        try:
            await asyncio.wait_for(entered.wait(), 15)
            await handle.cancel()
            with pytest.raises(WorkflowFailureError) as cancelled:
                await asyncio.wait_for(handle.result(), 15)
            assert isinstance(cancelled.value.cause, CancelledError)
            history = await handle.fetch_history()
        finally:
            release.set()

    [run] = await runtime_stores.runs.list_for_thread(agent.id, "t")
    assert run.status == (RunStatus.CANCELLED if boundary == "model" else RunStatus.IDLE)
    assert (await runtime_stores.threads.get(agent.id, "t")).status == ThreadStatus.CANCELLED
    [result] = completed
    assert result.run_id == run.id
    assert result.outcome == ("cancelled" if boundary == "model" else "completed")
    children.assert_awaited_once_with("t")
    sandboxes.close.assert_awaited_once_with("t")
    await Replayer(workflows=[AgentThreadWorkflow]).replay_workflow(history)


async def test_api_cancellation_wins_before_a_failed_workflow_finalization(
    runtime_stores: RuntimeStores,
) -> None:
    agent = _agent(FakeLLM([]))
    results: list[RunCompletion] = []

    async def handler(completion: RunCompletion) -> None:
        results.append(completion)

    ctx = ActivityContext(
        stores=runtime_stores,
        resolve_agent=static_agents({agent.id: agent}),
        run_completion_handler=handler,
    )
    runs = RunActivities(ctx)
    await runs.start_run(StartRunInput(agent.id, "t", "r", 3))
    assert await record_cancelled(runtime_stores, agent.id, "t", expected_run_id="r")
    stale = FinalizeRunInput(agent.id, "t", "r", "failed", 1, "activity interrupted")
    assert await runs.finalize_run(stale)
    await runs.notify_run_completed(stale)
    assert results == [RunCompletion(agent.id, "t", "r", "cancelled")]
    assert (await runtime_stores.runs.get("r")).status == RunStatus.CANCELLED
    await runs.start_run(StartRunInput(agent.id, "t", "next", 3))
    assert not await runs.finalize_run(stale)
