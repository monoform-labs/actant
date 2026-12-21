"""The prior run is visible, but a new Temporal execution has already accepted the send."""

import asyncio
from uuid import uuid4

import pytest
from actant.llm.providers.fake import FakeLLM, FakeResponse
from actant.runtime import AgentRuntime, TemporalRuntimeConfig
from actant.runtime.temporal.activities import TemporalRuntimeActivities
from actant.runtime.temporal.workflow import AgentThreadWorkflow
from actant.runtime.types.threads import ThreadStatus
from worker_fixtures import context, transcript, wait, worker
from temporalio.client import WorkflowFailureError
from temporalio.exceptions import CancelledError
from temporalio.testing import WorkflowEnvironment
from temporalio.worker import Worker


async def terminal(handle):
    try:
        return await asyncio.wait_for(handle.result(), 20)
    except WorkflowFailureError as failure:
        if isinstance(failure.cause, CancelledError):
            return "cancelled"
        raise


@pytest.mark.parametrize("previous", [True, False], ids=["reopened", "first"])
async def test_cancel_after_send_before_worker(stores, previous):
    llm = FakeLLM([FakeResponse(text="done"), FakeResponse(text="late")])
    ctx = context(stores, llm)
    config = TemporalRuntimeConfig(task_queue=uuid4().hex)
    async with await WorkflowEnvironment.start_local() as server:

        def polling():
            return Worker(
                server.client,
                task_queue=config.task_queue,
                workflows=[AgentThreadWorkflow],
                activities=TemporalRuntimeActivities(ctx).all,
            )

        runtime = AgentRuntime(client=server.client, stores=stores, config=config)
        old = None
        if previous:
            async with polling():
                workflow_id = await runtime.send_message("a", "t", "initial")
                first = server.client.get_workflow_handle(workflow_id)
                assert await terminal(first) == "stopped"
                old = (await first.describe()).run_id
        workflow_id = await runtime.send_message("a", "t", "do not run")
        handle = server.client.get_workflow_handle(workflow_id)
        queued = await handle.describe()
        assert queued.close_time is None and (not previous or old != queued.run_id)
        await asyncio.wait_for(runtime.cancel_thread("a", "t"), 8)
        snapshot = (await stores.threads.get("a", "t")).status
        async with polling():
            outcome = await terminal(handle)
    status = (await stores.threads.get("a", "t")).status
    assert snapshot == status == ThreadStatus.CANCELLED
    assert len(llm.calls) == int(previous)
    assert outcome == "cancelled"


@pytest.mark.parametrize("pause", ["callback", "finalizer"])
async def test_resend_after_successful_cancel_return(stores, pause):
    from actant.runtime.temporal.activities.runs import RunActivities
    from actant.runtime.temporal.types import FinalizeRunInput
    from temporalio import activity

    entered, finished, allowed, unblock = [asyncio.Event() for _ in range(4)]
    notifications = []

    async def notify(completion):
        notifications.append(completion.outcome)
        if pause == "callback" and len(notifications) == 1:
            finished.set()
            await wait(allowed)

    class Paused(FakeLLM):
        async def complete(self, *args, **kwargs):
            response = await super().complete(*args, **kwargs)
            if len(self.calls) == 1:
                entered.set()
                await wait(unblock)
            return response

    model = Paused([FakeResponse(text="stale"), FakeResponse(text="new reply")])
    ctx = context(stores, model, run_completion_handler=notify)

    @activity.defn(name="finalize_run")
    async def finalize_run(payload: FinalizeRunInput) -> bool:
        if pause == "finalizer" and not finished.is_set():
            finished.set()
            await wait(allowed)
        return await RunActivities(ctx).finalize_run(payload)

    async with worker(ctx, replace=[finalize_run]) as (runtime, send):
        old = await send("first")
        try:
            await wait(entered)
            await asyncio.wait_for(runtime.cancel_thread("a", "t"), 10)
            await wait(finished)
            before = (await stores.threads.get("a", "t")).status
            follow = await send("after return")
            allowed.set()
            first_result = await terminal(old)
            second_result = await terminal(follow)
        finally:
            allowed.set()
            unblock.set()
    assert before == ThreadStatus.CANCELLED
    assert first_result == second_result == "stopped"
    assert notifications == ["cancelled", "completed"]
    history = await transcript(stores)
    assert ("user", "after return") in history
    assert ("assistant", "new reply") in history
