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
