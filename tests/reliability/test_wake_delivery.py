"""Lose acknowledgement on each side of the server's acceptance boundary."""

import asyncio
from unittest.mock import AsyncMock, Mock

import pytest

from actant.runtime import admission
from actant.runtime.dispatch import DeliveryPending, wake
from actant.runtime.interfaces.receipts import Due
from actant.runtime.temporal.types import InboundMessage, ThreadInput
from worker_fixtures import context, worker


@pytest.mark.parametrize("started", [False, True])
async def test_lost_signal_acknowledgement_survives_execution_close(stores, started):
    ctx = context(stores)
    async with worker(ctx) as (runtime, _):
        client = runtime.client
        queue = runtime.config.task_queue
        workflow_id = runtime._workflow_id("a", "t")
        async with stores.thread_transaction("a", "t") as tx:
            request, _ = await admission.accept(
                tx,
                ThreadInput("a", "t"),
                InboundMessage("hello"),
                scope=runtime._scope,
                workflow_id=workflow_id,
            )
        target = Due("a", "t", request.request_id)

        async def drop(*args, **kwargs):
            if started:
                await client.start_workflow(*args, **kwargs)
            raise TimeoutError("acknowledgement lost")

        fault = Mock(start_workflow=AsyncMock(side_effect=drop))
        try:
            first = await wake(
                stores, fault, target, scope=runtime._scope, queue=queue, workflow_id=workflow_id
            )
        except DeliveryPending as error:
            assert error.receipt.request_id == request.request_id
        else:
            assert first.run_id is not None
        handle = client.get_workflow_handle(workflow_id)
        if started:
            assert await asyncio.wait_for(handle.result(), 10) == "stopped"
        retried = await wake(
            stores, client, target, scope=runtime._scope, queue=queue, workflow_id=workflow_id
        )
        assert retried.execution_id
        assert await asyncio.wait_for(handle.result(), 10) == "stopped"
        assert retried.execution_id == (await handle.describe()).run_id
        assert (
            await wake(
                stores, client, target, scope=runtime._scope, queue=queue, workflow_id=workflow_id
            )
        ).terminal
    assert len(await stores.runs.list_for_thread("a", "t")) == 1
    assert [m.content for m in await stores.messages.list_for_thread("a", "t")] == ["hello", "ok"]
