"""A workflow close is not a key-retention boundary."""

import asyncio
from dataclasses import replace

import pytest
from actant.llm.providers.fake import FakeLLM, FakeResponse
from actant.runtime import AgentRuntime, MessageConflict, SubmissionState
from worker_fixtures import context, worker


async def test_receipt_retries_after_close_preserve_identical_distinct_inputs(stores):
    model = FakeLLM([FakeResponse(text="one"), FakeResponse(text="two")])
    async with worker(context(stores, model)) as (runtime, _):
        assert await runtime.message_receipt("a", "t", key="1") is None
        with pytest.raises(KeyError):
            await stores.threads.get("a", "t")
        request = await runtime.submit_message("a", "t", "same", key="1")
        handle = runtime.client.get_workflow_handle(request.workflow_id)
        await asyncio.wait_for(handle.result(), 10)
        retry = await runtime.submit_message("a", "t", "same", key="1")
        assert retry.request_id == request.request_id
        assert retry.state == SubmissionState.COMPLETED
        assert retry.execution_id == request.execution_id
        assert retry == await runtime.message_receipt("a", "t", key="1")
        assert retry == await runtime.message_receipt("a", "t", request_id=retry.request_id)
        with pytest.raises(MessageConflict):
            await runtime.send_message("a", "t", "other", key="1")
        second = await runtime.submit_message("a", "t", "same", key="2")
        assert second.position == request.position + 1
        assert second.execution_id != request.execution_id
        await asyncio.wait_for(handle.result(), 10)
        assert len(model.calls) == 2


async def test_worker_recovers_a_crash_between_commit_and_dispatch(stores):
    async with worker(context(stores)) as (runtime, _):
        async with stores.thread_transaction("a", "t") as tx:
            receipt = await runtime.admit_message(tx, "first", key="1")
        other = AgentRuntime(
            client=runtime.client,
            stores=stores,
            config=replace(runtime.config, task_queue="elsewhere"),
        )
        assert await other.reconcile_pending() == 0
        assert await runtime.reconcile_pending() == 1
        handle = runtime.client.get_workflow_handle(receipt.workflow_id)
        assert await asyncio.wait_for(handle.result(), 10) == "stopped"
        current = await runtime.message_receipt("a", "t", key="1")
        assert current and current.state == SubmissionState.COMPLETED and current.generation == 1
        assert await runtime.reconcile_pending() == 0
