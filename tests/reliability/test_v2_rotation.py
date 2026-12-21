"""Reproduce the first task of a carried execution with an inbound signal already queued."""

import asyncio
from uuid import uuid4

import pytest
from actant.runtime import AgentRuntime, TemporalRuntimeConfig
from actant.runtime.temporal.activities import TemporalRuntimeActivities
from actant.runtime.temporal.types import InboundMessage, ThreadInput
from actant.runtime.temporal.workflow import AgentThreadWorkflow
from worker_fixtures import context, transcript
from temporalio.testing import WorkflowEnvironment
from temporalio.worker import Worker


@pytest.mark.parametrize("signal_key", ["carry", "new"])
async def test_signal_before_first_poll_of_carried_execution(stores, signal_key):
    ctx = context(stores)
    config = TemporalRuntimeConfig(task_queue=uuid4().hex)
    async with await WorkflowEnvironment.start_local() as server:
        runtime = AgentRuntime(client=server.client, stores=stores, config=config)
        before = ThreadInput(
            "a",
            "t",
            4,
            carry_inbox=[InboundMessage("previous", key="carry")],
            carry_keys=["carry"],
        )
        handle = await server.client.start_workflow(
            AgentThreadWorkflow.run,
            before,
            id=runtime._workflow_id("a", "t"),
            task_queue=config.task_queue,
        )
        await runtime.send_message(
            "a", "t", "next" if signal_key == "new" else "previous", key=signal_key
        )
        async with Worker(
            server.client,
            task_queue=config.task_queue,
            workflows=[AgentThreadWorkflow],
            activities=TemporalRuntimeActivities(ctx).all,
        ):
            assert await asyncio.wait_for(handle.result(), 12) == "stopped"
    inputs = [text for role, text in await transcript(stores) if role == "user"]
    assert inputs == (["previous", "next"] if signal_key == "new" else ["previous"])


@pytest.mark.parametrize("duplicate", [True, False], ids=["resend", "order"])
async def test_real_reserved_handoff(stores, monkeypatch, duplicate):
    from actant.runtime.temporal.types import FinalizeRunInput
    from worker_fixtures import PausedModel, wait
    from temporalio import activity
    from temporalio.client import WorkflowExecutionStatus, WorkflowHandle

    held, release_cancel, committing, commit = [asyncio.Event() for _ in range(4)]
    model = PausedModel()
    ctx = context(stores, model)
    acts = TemporalRuntimeActivities(ctx)
    config = TemporalRuntimeConfig(task_queue=uuid4().hex)

    @activity.defn(name="finalize_run")
    async def finalize_run(payload: FinalizeRunInput) -> bool:
        value = await acts.runs.finalize_run(payload)
        committing.set()
        await wait(commit)
        return value

    cancel = WorkflowHandle.cancel

    async def wire(handle, *args, **kwargs):
        held.set()
        await wait(release_cancel)
        return await cancel(handle, *args, **kwargs)

    monkeypatch.setattr(WorkflowHandle, "cancel", wire)
    async with await WorkflowEnvironment.start_local() as server:
        runtime = AgentRuntime(client=server.client, stores=stores, config=config)

        def polling():
            return Worker(
                server.client,
                task_queue=config.task_queue,
                workflows=[AgentThreadWorkflow],
                activities=[
                    finalize_run if fn.__name__ == "finalize_run" else fn for fn in acts.all
                ],
            )

        pool = polling()
        polling_task = asyncio.create_task(pool.run())
        cancel_request = None
        try:
            wf = await runtime.send_message("a", "t", "first")
            await wait(model.entered[0])
            current = server.client.get_workflow_handle(wf)
            previous = (await current.describe()).run_id
            old = server.client.get_workflow_handle(wf, run_id=previous)
            await runtime.send_message("a", "t", "carried", key="carry")
            cancel_request = asyncio.create_task(runtime.cancel_thread("a", "t"))
            await wait(held)
            model.release[0].set()
            await wait(committing)
            shutdown = asyncio.create_task(pool.shutdown())
            # Let the pollers leave while the first workflow task still owns a local activity.
            await asyncio.sleep(0.4)
            commit.set()
            await asyncio.wait_for(shutdown, 10)
            await polling_task
            desc = await old.describe()
            assert desc.status == WorkflowExecutionStatus.CONTINUED_AS_NEW
            assert (await current.describe()).run_id != previous
            release_cancel.set()
            await asyncio.wait_for(cancel_request, 10)
            if duplicate:
                await runtime.send_message("a", "t", "carried", key="carry")
            await runtime.send_message("a", "t", "fresh", key="fresh")
            model.release_all()
            async with polling():
                assert await asyncio.wait_for(current.result(), 12) == "stopped"
        finally:
            model.release_all()
            release_cancel.set()
            commit.set()
            if cancel_request:
                await asyncio.gather(cancel_request, return_exceptions=True)
            if not polling_task.done():
                await pool.shutdown()
                await polling_task
    inputs = [text for role, text in await transcript(stores) if role == "user"]
    assert inputs == ["first", "carried", "fresh"]
