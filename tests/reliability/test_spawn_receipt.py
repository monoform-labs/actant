"""Prove a duplicate workflow start describes this exact queued brief."""

import asyncio
from uuid import uuid4

import pytest
from temporalio.client import Client
from temporalio.testing import WorkflowEnvironment
from temporalio.worker import Worker
from worker_fixtures import context, transcript

from actant.runtime import AgentRuntime, CancellationState, DeliveryPending, TemporalRuntimeConfig
from actant.runtime.temporal.activities import TemporalRuntimeActivities
from actant.runtime.temporal.workflow import AgentThreadWorkflow


@pytest.mark.parametrize("cancel", [False, True])
async def test_spawn_lost_reply_before_the_first_poll(stores, monkeypatch, cancel):
    config = TemporalRuntimeConfig(task_queue=uuid4().hex)
    original = Client.start_workflow
    calls = []

    async def start(client, *args, **kwargs):
        calls.append(kwargs["id"])
        handle = await original(client, *args, **kwargs)
        if len(calls) == 1:
            raise TimeoutError
        return handle

    monkeypatch.setattr(Client, "start_workflow", start)
    async with await WorkflowEnvironment.start_local() as server:
        runtime = AgentRuntime(client=server.client, stores=stores, config=config)
        with pytest.raises(DeliveryPending) as failure:
            await runtime.spawn("a", "t", "first")
        await runtime.spawn("a", "t", "other")
        receipt = await runtime.message_receipt(
            "a", "t", request_id=failure.value.receipt.request_id
        )
        assert receipt and receipt.execution_id
        handle = server.client.get_workflow_handle(
            receipt.workflow_id, run_id=receipt.execution_id
        )
        if cancel:
            assert (await runtime.cancel_thread("a", "t")).state == CancellationState.CONFIRMED
        async with Worker(
            server.client,
            task_queue=config.task_queue,
            workflows=[AgentThreadWorkflow],
            activities=TemporalRuntimeActivities(context(stores)).all,
        ):
            result = await asyncio.wait_for(handle.result(), 12)
        assert result == ("cancelled" if cancel else "stopped")
        assert len(calls) == 2
        assert [text for role, text in await transcript(stores) if role == "user"] == (
            [] if cancel else ["first"]
        )
