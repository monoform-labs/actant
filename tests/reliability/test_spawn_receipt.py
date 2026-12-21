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


async def test_a_later_signal_cannot_admit_a_brief_while_the_server_rejects_spawn(
    stores, monkeypatch
):
    import actant.runtime.admission as admission
    import actant.runtime.dispatch as dispatch
    from worker_fixtures import worker, wait

    reached, release = asyncio.Event(), asyncio.Event()
    starts = []

    async def reject(client, item, queue):
        starts.append(item.receipt)
        reached.set()
        await wait(release)
        return None

    monkeypatch.setattr(dispatch, "_spawn", reject)
    async with worker(context(stores)) as (runtime, _):
        first = asyncio.create_task(runtime.spawn("a", "t", "rejected"))
        try:
            await wait(reached)
            async with stores.thread_transaction("a", "t") as tx:
                following = await runtime.admit_message(tx, "next", key="second")
                saved = await admission.accepted_message(tx, "second")
                assert saved
                assert await admission.available(tx, [saved[1]]) == []
            with pytest.raises(DeliveryPending) as raised:
                await runtime.dispatch_message(following)
            assert raised.value.receipt == following
        finally:
            release.set()
            await first
        rejected = await runtime.message_receipt("a", "t", request_id=starts[0].request_id)
        assert rejected and rejected.state == "failed" and rejected.run_id is None
        sent = await runtime.dispatch_message(following)
        handle = runtime.client.get_workflow_handle(sent.workflow_id)
        assert await asyncio.wait_for(handle.result(), 10) == "stopped"
        assert [text for role, text in await transcript(stores) if role == "user"] == ["next"]


@pytest.mark.parametrize("change", ["queue", "settings"])
async def test_same_carry_message_alone_is_not_a_spawn_acknowledgement(change):
    from dataclasses import replace
    from actant.runtime.admission import Envelope, MessageReceipt
    from actant.runtime.dispatch import _spawn
    from actant.runtime.temporal.types import InboundMessage, ThreadInput

    queue = uuid4().hex
    receipt = MessageReceipt("a", "t", "one", 1, uuid4().hex)
    message = InboundMessage("brief", request_id="one", position=1)
    settings = ThreadInput("a", "t", sandbox_id="expected")
    async with await WorkflowEnvironment.start_local() as server:
        handle = await server.client.start_workflow(
            AgentThreadWorkflow.run,
            replace(settings, carry_inbox=[message]),
            id=receipt.workflow_id,
            task_queue=queue,
        )
        try:
            duplicate = Envelope(receipt, message, settings)
            if change == "queue":
                queue = uuid4().hex
            else:
                duplicate = replace(duplicate, settings=replace(settings, sandbox_id="other"))
            assert await _spawn(server.client, duplicate, queue) is None
        finally:
            await handle.terminate()
