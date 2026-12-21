"""Cancel a child only, or cancel while a persisted outcome is waiting for delivery."""

import asyncio
from uuid import uuid4

from actant.llm.messages import Message
from actant.llm.providers.fake import FakeLLM, FakeResponse
from actant.runtime import AgentRuntime, TemporalRuntimeConfig
from actant.runtime.temporal.activities import TemporalRuntimeActivities
from actant.runtime.temporal.types import CompactionConfig, RunTurnInput, TurnResult
from actant.runtime.temporal.workflow import WORKFLOWS
from worker_fixtures import context, wait, worker
from temporalio import activity
from temporalio.client import WorkflowFailureError
from temporalio.exceptions import ApplicationError, CancelledError
from temporalio.testing import WorkflowEnvironment
from temporalio.worker import Worker


async def test_aborted_background_summary_is_not_a_thread_cancel(stores):
    entered, release, writing, stop_summary, measured = [asyncio.Event() for _ in range(5)]
    callbacks = []

    class Model(FakeLLM):
        async def complete(self, *args, **kwargs):
            if activity.info().activity_type == "summarize_context":
                writing.set()
                await wait(stop_summary)
                return Message(role="assistant", content="background summary")
            result = await super().complete(*args, **kwargs)
            if result.content == "answer one":
                entered.set()
                await wait(release)
            return result

    async def notify(c):
        callbacks.append(c.outcome)

    model = Model(
        [
            FakeResponse(text="answer one", input_tokens=9000),
            FakeResponse(text="blocking summary"),
            FakeResponse(text="answer two"),
        ],
        context_window_tokens=10_000,
    )
    ctx = context(stores, model, run_completion_handler=notify)
    await stores.messages.append_user("a", "t", "earlier")
    await stores.messages.append_assistant(
        "a", "t", "earlier", Message(role="assistant", content="previous", input_tokens=6500)
    )
    config = TemporalRuntimeConfig(
        task_queue=uuid4().hex, context_compaction=CompactionConfig(threshold=0.8, background=0.5)
    )
    acts = TemporalRuntimeActivities(ctx)

    @activity.defn(name="run_turn")
    async def run_turn(payload: RunTurnInput) -> TurnResult:
        result = await acts.runs.run_turn(payload)
        if result.compaction:
            measured.set()
        return result

    async with await WorkflowEnvironment.start_local() as server:
        runtime = AgentRuntime(client=server.client, stores=stores, config=config)
        async with Worker(
            server.client,
            task_queue=config.task_queue,
            workflows=WORKFLOWS,
            activities=[run_turn if a.__name__ == "run_turn" else a for a in acts.all],
        ):
            workflow_id = await runtime.send_message("a", "t", "one")
            handle = server.client.get_workflow_handle(workflow_id)
            try:
                await wait(entered)
                await runtime.send_message("a", "t", "two")
                release.set()
                await wait(writing)
                await wait(measured)
                child = server.client.get_workflow_handle(workflow_id + "-summary")
                await child.cancel()
                try:
                    result = await asyncio.wait_for(handle.result(), 15)
                except WorkflowFailureError as failure:
                    result = type(failure.cause).__name__
            finally:
                release.set()
                stop_summary.set()
    state = (await stores.threads.get("a", "t")).status.value
    inputs = [
        m.content
        for m in await stores.messages.list_for_thread("a", "t")
        if m.role == "user" and m.kind == "message"
    ]
    assert result == "stopped" and state == "idle"
    assert "two" in inputs and callbacks == ["completed", "completed"]


async def test_cancel_during_notification_retry(stores):
    waiting = asyncio.Event()
    delivered = []
    attempts = []

    async def notify(c):
        attempts.append(c.outcome)
        if len(attempts) == 1:
            waiting.set()
            raise ApplicationError("delivery needs a retry")
        delivered.append(c.outcome)

    ctx = context(stores, run_completion_handler=notify)
    async with worker(ctx) as (runtime, send):
        handle = await send("answer this")
        await wait(waiting)
        await runtime.cancel_thread("a", "t")
        try:
            await asyncio.wait_for(handle.result(), 12)
        except WorkflowFailureError as failure:
            assert isinstance(failure.cause, CancelledError)
    [run] = await stores.runs.list_for_thread("a", "t")
    assert run.status.value == "idle"
    assert delivered == ["completed"]
