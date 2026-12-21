"""Delay the real server RPC on either side of execution reuse."""

import asyncio
from unittest.mock import AsyncMock, Mock

import pytest
from runtime_fixtures import legacy_handle, running_runtime, static_agents
from temporalio.client import WorkflowFailureError, WorkflowHandle
from temporalio.exceptions import CancelledError
from temporalio.service import RPCError, RPCStatusCode
from temporalio.testing import WorkflowEnvironment
from temporalio.worker import Replayer, Worker
from test_workflow_cancel_finalization import _ParkTool
from test_workflow_thread import _agent, _tool_call

from actant.llm.providers.fake import FakeLLM, FakeResponse
from actant.runtime import AgentRuntime, TemporalRuntimeConfig
from actant.runtime.exceptions import ThreadNotFoundError
from actant.runtime.stores import RuntimeStores
from actant.runtime.temporal.activities import ActivityContext, TemporalRuntimeActivities
from actant.runtime.temporal.workflow import AgentThreadWorkflow
from actant.runtime.types.threads import RunStatus, ThreadStatus
from actant.tools.calls import ToolCallStatus


@pytest.mark.parametrize("delay", ["outbound", "response"])
async def test_cancel_targets_just_the_observed_execution(
    runtime_stores: RuntimeStores, monkeypatch: pytest.MonkeyPatch, delay: str
) -> None:
    paused, continue_rpc = asyncio.Event(), asyncio.Event()
    entered = [asyncio.Event() for _ in range(3)]
    ready = [asyncio.Event() for _ in range(3)]
    targets: list[str | None] = []

    class Paused(FakeLLM):
        async def complete(self, *args, **kwargs):
            index = len(self.calls)
            answer = await super().complete(*args, **kwargs)
            entered[index].set()
            await asyncio.wait_for(ready[index].wait(), 30)
            return answer

    agent = _agent(Paused([FakeResponse(text=f"answer {i}") for i in range(3)]))
    ctx = ActivityContext(stores=runtime_stores, resolve_agent=static_agents({agent.id: agent}))
    original_cancel = WorkflowHandle.cancel

    async def delay_rpc() -> None:
        paused.set()
        await asyncio.wait_for(continue_rpc.wait(), 20)

    async def cancel(handle, *args, **kwargs):
        targets.append(handle.run_id)
        if delay == "outbound":
            await delay_rpc()
        try:
            return await original_cancel(handle, *args, **kwargs)
        finally:
            if delay == "response":
                await delay_rpc()

    monkeypatch.setattr(WorkflowHandle, "cancel", cancel)
    async with running_runtime(ctx) as runtime:
        client = runtime.client
        key = await runtime.send_message(agent.id, "t", "first")
        await asyncio.wait_for(entered[0].wait(), 10)
        original = (await client.get_workflow_handle(key).describe()).run_id
        old = client.get_workflow_handle(key, run_id=original)
        if delay == "response":
            ready[0].set()
            await asyncio.wait_for(old.result(), 10)
        request = asyncio.create_task(runtime.cancel_thread(agent.id, "t"))
        try:
            await asyncio.wait_for(paused.wait(), 10)
            if delay == "outbound":
                ready[0].set()
                await asyncio.wait_for(old.result(), 10)
            assert await runtime.send_message(agent.id, "t", "next") == key
            await asyncio.wait_for(entered[1].wait(), 10)
            current = client.get_workflow_handle(key)
            assert (await current.describe()).run_id != original
            child = await runtime.send_message(agent.id, "child", "report", parent_thread_id="t")
            await asyncio.wait_for(entered[2].wait(), 10)
            if delay == "response":
                # Both snapshots are idle, with a whole new run between them.
                ready[1].set()
                await asyncio.wait_for(current.result(), 10)
            continue_rpc.set()
            await asyncio.wait_for(request, 10)
            assert targets == [original]
            assert (
                await runtime_stores.threads.get(agent.id, "child")
            ).status == ThreadStatus.ACTIVE
            ready[1].set()
            ready[2].set()
            assert await asyncio.wait_for(current.result(), 10) == "stopped"
            assert (
                await asyncio.wait_for(client.get_workflow_handle(child).result(), 10) == "stopped"
            )
            assert (await runtime_stores.threads.get(agent.id, "t")).status == ThreadStatus.IDLE
        finally:
            continue_rpc.set()
            for event in ready:
                event.set()
            await request


async def test_unknown_thread_is_not_created_by_cancel(runtime_stores: RuntimeStores) -> None:
    client = Mock()
    handle = client.get_workflow_handle.return_value
    handle.describe = AsyncMock(side_effect=RPCError("unknown", RPCStatusCode.NOT_FOUND, b""))
    runtime = AgentRuntime(client=client, stores=runtime_stores)
    with pytest.raises(ThreadNotFoundError):
        await runtime.cancel_thread("a", "unknown")
    with pytest.raises(KeyError):
        await runtime_stores.threads.get("a", "unknown")
    handle.cancel.assert_not_called()


async def test_failed_cancel_rpc_keeps_the_live_owner(runtime_stores: RuntimeStores) -> None:
    client = Mock()
    handle = legacy_handle("a", "t", "legacy", "execution")
    client.get_workflow_handle.return_value = handle
    runtime = AgentRuntime(client=client, stores=runtime_stores)
    handle.cancel = AsyncMock(side_effect=RPCError("denied", RPCStatusCode.PERMISSION_DENIED, b""))
    thread = await runtime_stores.threads.get_or_create("a", "t")
    thread.status = ThreadStatus.ACTIVE
    thread.active_run_id = "legacy"
    await runtime_stores.threads.update(thread)
    with pytest.raises(RPCError) as failure:
        await runtime.cancel_thread("a", "t")
    assert failure.value.status == RPCStatusCode.PERMISSION_DENIED
    assert await runtime_stores.threads.get("a", "t") == thread


async def test_replacement_while_resolving_legacy_execution_aborts_cancel(
    runtime_stores: RuntimeStores,
) -> None:
    client = Mock()
    handle = client.get_workflow_handle.return_value
    thread = await runtime_stores.threads.get_or_create("a", "t")
    thread.status = ThreadStatus.ACTIVE
    thread.active_run_id = "legacy"
    await runtime_stores.threads.update(thread)

    async def replace(**kwargs):
        thread.active_run_id = "new"
        await runtime_stores.threads.update(thread)
        return await legacy_handle("a", "t", "new", "new-execution").describe()

    handle.run_id = "new-execution"
    handle.query = legacy_handle("a", "t", "legacy", "new-execution").query
    handle.describe = replace
    handle.cancel = AsyncMock()
    runtime = AgentRuntime(client=client, stores=runtime_stores)
    await runtime.cancel_thread("a", "t")
    handle.cancel.assert_not_awaited()
    assert await runtime_stores.threads.get("a", "t") == thread


@pytest.mark.parametrize("when", ["before_check", "before_rpc"])
@pytest.mark.parametrize("descendants", [False, True])
async def test_cancel_cannot_follow_a_queued_message_into_another_logical_run(
    runtime_stores: RuntimeStores, monkeypatch: pytest.MonkeyPatch, when: str, descendants: bool
) -> None:
    entered, ready = [asyncio.Event(), asyncio.Event()], [asyncio.Event(), asyncio.Event()]
    waiting, proceed = asyncio.Event(), asyncio.Event()
    cancelled = []

    class Paused(FakeLLM):
        async def complete(self, *args, **kwargs):
            slot = len(self.calls)
            reply = await super().complete(*args, **kwargs)
            entered[slot].set()
            await asyncio.wait_for(ready[slot].wait(), 25)
            return reply

    original_cancel = WorkflowHandle.cancel
    original_update = WorkflowHandle.execute_update

    async def hold() -> None:
        waiting.set()
        await asyncio.wait_for(proceed.wait(), 15)

    async def cancel(handle, **kwargs):
        if when == "before_rpc":
            await hold()
        cancelled.append(handle.run_id)
        return await original_cancel(handle, **kwargs)

    async def update(handle, *args, **kwargs):
        if when == "before_check":
            await hold()
        return await original_update(handle, *args, **kwargs)

    monkeypatch.setattr(WorkflowHandle, "cancel", cancel)
    monkeypatch.setattr(WorkflowHandle, "execute_update", update)
    agent = _agent(Paused([FakeResponse(text="one"), FakeResponse(text="two")]))
    ctx = ActivityContext(stores=runtime_stores, resolve_agent=static_agents({agent.id: agent}))
    async with running_runtime(ctx) as runtime:
        if descendants:
            ctx.cancel_descendants = runtime._cancel_descendants
        key = await runtime.send_message(agent.id, "t", "first")
        handle = runtime.client.get_workflow_handle(key)
        await asyncio.wait_for(entered[0].wait(), 10)
        first = (await handle.describe()).run_id
        await runtime.send_message(agent.id, "t", "second", key="queued")
        request = asyncio.create_task(runtime.cancel_thread(agent.id, "t"))
        try:
            await asyncio.wait_for(waiting.wait(), 10)
            ready[0].set()
            await asyncio.wait_for(entered[1].wait(), 10)
            current = (await handle.describe()).run_id
            proceed.set()
            stopped = await asyncio.wait_for(request, 10)
            ready[1].set()
            assert await asyncio.wait_for(handle.result(), 10) == "stopped"
            assert cancelled == ([first] if when == "before_rpc" else [])
            # The durable stop is visible before either delayed RPC. The
            # selected run hands off without committing its late answer.
            assert current != first
            assert stopped.execution_id == first and stopped.acknowledged
            assert stopped.cleanup_complete and stopped.descendants_complete == descendants
            assert stopped.state == ("confirmed" if descendants else "accepted")
            queued = await runtime.message_receipt(agent.id, "t", key="queued")
            assert queued and queued.execution_id == current and queued.state == "completed"
            assert queued.run_id and stopped.run_id and queued.run_id != stopped.run_id
            assert (await runtime_stores.runs.get(stopped.run_id)).status == RunStatus.CANCELLED
            assert (await runtime_stores.runs.get(queued.run_id)).status == RunStatus.IDLE
            assert (await runtime_stores.threads.get(agent.id, "t")).status == ThreadStatus.IDLE
            rows = await runtime_stores.messages.list_for_thread(agent.id, "t")
            assert [m.content for m in rows] == ["first", "second", "two"]
            first_history = await runtime.client.get_workflow_handle(
                key, run_id=first
            ).fetch_history()
            await Replayer(workflows=[AgentThreadWorkflow]).replay_workflow(first_history)
        finally:
            proceed.set()
            ready[0].set()
            ready[1].set()
            await request


async def test_targeted_cancel_is_durable_without_a_polling_worker(runtime_stores: RuntimeStores):
    call = _tool_call("park")
    agent = _agent(FakeLLM([FakeResponse(tool_calls=[call])]), [_ParkTool()])
    completed = AsyncMock()
    ctx = ActivityContext(
        stores=runtime_stores,
        resolve_agent=static_agents({agent.id: agent}),
        run_completion_handler=completed,
    )
    activities = TemporalRuntimeActivities(ctx)
    config = TemporalRuntimeConfig(task_queue="offline-cancellation")
    async with await WorkflowEnvironment.start_local() as env:

        def worker() -> Worker:
            return Worker(
                env.client,
                task_queue=config.task_queue,
                workflows=[AgentThreadWorkflow],
                activities=activities.all,
            )

        runtime = AgentRuntime(client=env.client, stores=runtime_stores, config=config)
        async with worker():
            key = await runtime.send_message(agent.id, "t", "first")
            async with asyncio.timeout(15):
                while True:
                    pending = await runtime_stores.tool_calls.get_open_for_thread(agent.id, "t")
                    if pending and pending[0].status == ToolCallStatus.WAITING:
                        break
                    await asyncio.sleep(0.02)
        await asyncio.wait_for(runtime.cancel_thread(agent.id, "t"), 10)
        [run] = await runtime_stores.runs.list_for_thread(agent.id, "t")
        assert run.status == RunStatus.CANCELLED
        assert await runtime_stores.messages.tool_result_ids(agent.id, "t") == {call.id}
        async with worker():
            handle = env.client.get_workflow_handle(key)
            with pytest.raises(WorkflowFailureError) as cancelled:
                await asyncio.wait_for(handle.result(), 15)
            assert isinstance(cancelled.value.cause, CancelledError)
            history = await handle.fetch_history()
    completed.assert_awaited_once()
    assert completed.await_args is not None and completed.await_args.args[0].outcome == "cancelled"
    await Replayer(workflows=[AgentThreadWorkflow]).replay_workflow(history)
