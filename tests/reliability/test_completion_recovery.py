"""A workflow can close after bounded delivery failures. The obligation stays visible."""

import asyncio
from dataclasses import replace
from unittest.mock import AsyncMock
from uuid import uuid4

from temporalio.testing import WorkflowEnvironment

from actant.runtime import AgentRuntime, TemporalRuntimeConfig
from actant.runtime.local import LocalThreadRuntime
from actant.runtime.temporal.types import InboundMessage, ThreadInput
from worker_fixtures import context


async def test_automatic_retry_recovers_after_workflow_close_only_on_its_queue(stores):
    attempts = []
    available = asyncio.Event()

    async def notify(completion):
        attempts.append(completion.delivery_id)
        if not available.is_set():
            raise RuntimeError("offline")

    ctx = context(stores, run_completion_handler=notify)
    config = TemporalRuntimeConfig(task_queue=uuid4().hex)
    async with await WorkflowEnvironment.start_local() as env:

        def runtime(queue):
            return AgentRuntime(
                client=env.client,
                stores=stores,
                resolve_agent=ctx.resolve_agent,
                run_completion_handler=notify,
                config=replace(config, task_queue=queue),
            )

        worker = runtime(config.task_queue)
        polling = asyncio.create_task(worker.run_worker())
        try:
            workflow = await worker.send_message("a", "t", "go")
            handle = env.client.get_workflow_handle(workflow)
            assert await asyncio.wait_for(handle.result(), 20) == "stopped"
            [run] = await stores.runs.list_for_thread("a", "t")
            assert attempts == [run.id] * 3
            async with stores.thread_transaction("a", "t") as tx:
                row = await tx.receipts.get("completion", run.id)
                assert row is not None and row.state == "pending"
                await tx.receipts.put(replace(row, ready_at=0))
            available.set()
            assert await runtime("elsewhere").reconcile_pending() == 0
            assert (
                sum(await asyncio.gather(worker.reconcile_pending(), worker.reconcile_pending()))
                == 1
            )
            assert attempts == [run.id] * 4
            assert await worker.reconcile_pending() == 0
        finally:
            await worker.shutdown()
            await polling


async def test_local_callback_retry_does_not_open_another_run(stores):
    import pytest

    hook = AsyncMock(side_effect=[RuntimeError("offline"), None])
    local = LocalThreadRuntime(context(stores, run_completion_handler=hook))
    with pytest.raises(RuntimeError, match="offline"):
        await local.run(ThreadInput("a", "t", 3), [InboundMessage("hi")])
    [run] = await stores.runs.list_for_thread("a", "t")
    assert await local.retry_completion("a", "t", run.id)
    assert not await local.retry_completion("a", "t", run.id)
    assert hook.await_args_list[0] == hook.await_args_list[1]
