"""A cancelled workflow's surviving model activity must not poison its next run."""

import asyncio
from contextlib import asynccontextmanager
from unittest.mock import AsyncMock, Mock

import pytest
from runtime_fixtures import static_agents
from test_workflow_thread import _RecordingEvents, _agent, _tool_call

from actant.core import JSONObject
from actant.llm.providers.fake import FakeLLM, FakeResponse
from actant.llm.providers.openai import OpenAIProvider
from actant.runtime import AgentRuntime
from actant.runtime.cancellation import record_cancelled
from actant.runtime.stores import RuntimeStores
from actant.runtime.temporal.activities.context import ActivityContext
from actant.runtime.temporal.activities.runs import RunActivities
from actant.runtime.temporal.activities.threads import ThreadActivities
from actant.runtime.temporal.types import (
    ApplyThreadCancellationInput,
    FinalizeRunInput,
    RunTurnInput,
    StartRunInput,
)
from actant.runtime.types.threads import RunStatus, ThreadStatus
from actant.tools.calls import ToolCallStatus


class LateLLM(FakeLLM):
    def __init__(self, *, with_tool: bool = True):
        super().__init__(
            [
                FakeResponse(tool_calls=[_tool_call("echo")])
                if with_tool
                else FakeResponse(text="late")
            ]
        )
        self.started = asyncio.Event()
        self.release = asyncio.Event()

    async def complete(self, *args, **kwargs):
        self.started.set()
        await self.release.wait()
        return await super().complete(*args, **kwargs)


@pytest.mark.parametrize("during_commit", [False, True])
@pytest.mark.parametrize("restarted", [False, True])
@pytest.mark.parametrize("with_tool", [False, True])
async def test_cancelled_turn_cannot_leave_orphan_call(
    runtime_stores: RuntimeStores,
    monkeypatch: pytest.MonkeyPatch,
    during_commit: bool,
    restarted: bool,
    with_tool: bool,
) -> None:
    llm = LateLLM(with_tool=with_tool)
    agent = _agent(llm)
    stores = runtime_stores
    events = _RecordingEvents()
    activities = RunActivities(
        ActivityContext(
            stores=stores, resolve_agent=static_agents({agent.id: agent}), event_sink=events
        )
    )
    await activities.start_run(StartRunInput(agent.id, "thread", "old", 5))
    cancelled = False

    async def cancel_and_restart() -> None:
        nonlocal cancelled
        cancelled = True
        await record_cancelled(stores, agent.id, "thread", expected_run_id="old")
        if restarted:
            await activities.start_run(StartRunInput(agent.id, "thread", "new", 5))

    task = asyncio.create_task(
        activities.run_turn(RunTurnInput(agent.id, "thread", "old", "turn", 1))
    )
    try:
        await asyncio.wait_for(llm.started.wait(), 5)
        if during_commit:
            transaction = stores.thread_transaction

            @asynccontextmanager
            async def delayed_commit(*args, **kwargs):
                # The model has already returned. Cancel just before taking the lock.
                if not cancelled:
                    await cancel_and_restart()
                async with transaction(*args, **kwargs) as tx:
                    yield tx

            monkeypatch.setattr(stores, "thread_transaction", delayed_commit)
        else:
            await cancel_and_restart()
    finally:
        llm.release.set()
        result = await asyncio.wait_for(task, 5)

    assert cancelled and len(llm.calls) == 1
    assert not result.tool_calls and not result.reminded and result.stop_reason
    assert not any(kind in {"assistant", "tool_call"} for kind, _ in events.events)
    assert not await stores.tool_calls.get_by_run("old")
    assert not await stores.messages.list_for_thread(agent.id, "thread")
    old = await stores.runs.get("old")
    assert old.status == RunStatus.CANCELLED and old.turn_count == 0
    thread = await stores.threads.get(agent.id, "thread")
    assert thread.turn_count == 0
    assert thread.active_run_id == ("new" if restarted else None)
    assert thread.status == (ThreadStatus.ACTIVE if restarted else ThreadStatus.CANCELLED)


async def test_late_cleanup_leaves_successor_and_its_calls_alone(
    runtime_stores: RuntimeStores,
) -> None:
    stores = runtime_stores
    call = _tool_call("echo")
    agent = _agent(FakeLLM([FakeResponse(tool_calls=[call])]))
    children = AsyncMock()
    context = ActivityContext(
        stores=stores, resolve_agent=static_agents({agent.id: agent}), cancel_children=children
    )
    activities = RunActivities(context)
    from dataclasses import replace
    from temporalio.testing import ActivityEnvironment

    start = StartRunInput(agent.id, "thread", "old", 5)
    client = Mock()
    runtime = AgentRuntime(client=client, stores=stores)
    env = ActivityEnvironment()
    env.info = replace(
        env.info,
        workflow_id=runtime._workflow_id(agent.id, "thread"),
        workflow_run_id="execution",
        namespace=runtime.config.namespace,
        task_queue=runtime.config.task_queue,
    )
    await env.run(activities.start_run, start)

    async def replace_run() -> None:
        await env.run(
            activities.finalize_run, FinalizeRunInput(agent.id, "thread", "old", "cancelled", 0)
        )
        await activities.start_run(StartRunInput(agent.id, "thread", "new", 5))
        await activities.run_turn(RunTurnInput(agent.id, "thread", "new", "next", 1))
        await stores.tool_calls.update_status(call.id, ToolCallStatus.WAITING)

    client.get_workflow_handle.return_value.execute_update = AsyncMock(return_value=True)
    client.get_workflow_handle.return_value.cancel = replace_run
    await runtime.cancel_thread(agent.id, "thread")
    # Old workflow cleanup, finalization and start may all be redelivered.
    await ThreadActivities(context).apply_thread_cancellation(
        ApplyThreadCancellationInput(agent.id, "thread", "old")
    )
    await activities.finalize_run(FinalizeRunInput(agent.id, "thread", "old", "completed", 0))
    await activities.start_run(start)
    children.assert_not_awaited()
    thread = await stores.threads.get(agent.id, "thread")
    assert thread.active_run_id == "new" and thread.status == ThreadStatus.ACTIVE
    assert thread.turn_count == 1
    assert (await stores.runs.get("old")).status == RunStatus.CANCELLED
    assert (await stores.runs.get("new")).status == RunStatus.ACTIVE
    assert (await stores.tool_calls.get(call.id)).status == ToolCallStatus.WAITING
    assert [m.role for m in await stores.messages.list_for_thread(agent.id, "thread")] == [
        "assistant"
    ]


async def test_late_finalizer_cannot_announce_an_old_run_after_its_successor_ends(
    runtime_stores: RuntimeStores,
) -> None:
    agent = _agent(FakeLLM([]))
    events = _RecordingEvents()
    context = ActivityContext(
        stores=runtime_stores, resolve_agent=static_agents({agent.id: agent}), event_sink=events
    )
    runs = RunActivities(context)
    old = FinalizeRunInput(agent.id, "t", "old", "cancelled", 0)
    await runs.start_run(StartRunInput(agent.id, "t", "old", 5))
    await runs.finalize_run(old)
    await runs.start_run(StartRunInput(agent.id, "t", "new", 5))
    latest = FinalizeRunInput(agent.id, "t", "new", "completed", 0)
    await runs.finalize_run(latest)
    await runs.finalize_run(old)
    assert events.events == [("complete", "cancelled"), ("complete", "completed")]
    context.run_completion_handler = AsyncMock()
    assert not await runs.finalize_run(old)
    # A delivery lost after commit can still schedule its own notification.
    assert await runs.finalize_run(latest)


async def test_cancel_after_commit_keeps_one_result_and_both_counts(
    runtime_stores: RuntimeStores,
) -> None:
    stores = runtime_stores
    call = _tool_call("echo")
    agent = _agent(FakeLLM([FakeResponse(tool_calls=[call])]))
    activities = RunActivities(
        ActivityContext(stores=stores, resolve_agent=static_agents({agent.id: agent}))
    )
    await activities.start_run(StartRunInput(agent.id, "thread", "old", 5))
    await activities.run_turn(RunTurnInput(agent.id, "thread", "old", "turn", 1))
    for _ in range(2):
        await record_cancelled(stores, agent.id, "thread", expected_run_id="old")
        await activities.finalize_run(FinalizeRunInput(agent.id, "thread", "old", "cancelled", 1))
    messages = await stores.messages.list_for_thread(agent.id, "thread")
    wire = OpenAIProvider.convert_messages(messages)
    calls = [item["call_id"] for item in wire if item["type"] == "function_call"]
    outputs = [item["call_id"] for item in wire if item["type"] == "function_call_output"]
    assert calls == outputs == [call.id]
    assert (await stores.runs.get("old")).turn_count == 1
    assert (await stores.threads.get(agent.id, "thread")).turn_count == 1


async def test_failed_commit_leaves_no_partial_turn(
    runtime_stores: RuntimeStores, monkeypatch: pytest.MonkeyPatch
) -> None:
    stores = runtime_stores
    agent = _agent(FakeLLM([FakeResponse(tool_calls=[_tool_call("echo")])]))
    activities = RunActivities(
        ActivityContext(stores=stores, resolve_agent=static_agents({agent.id: agent}))
    )
    await activities.start_run(StartRunInput(agent.id, "thread", "old", 5))
    transaction = stores.thread_transaction

    @asynccontextmanager
    async def interrupted(*args, **kwargs):
        async with transaction(*args, **kwargs) as tx:
            yield tx
            if await tx.tool_calls.get_by_run("old"):
                raise asyncio.CancelledError

    monkeypatch.setattr(stores, "thread_transaction", interrupted)
    with pytest.raises(asyncio.CancelledError):
        await activities.run_turn(RunTurnInput(agent.id, "thread", "old", "turn", 1))
    assert not await stores.messages.list_for_thread(agent.id, "thread")
    assert not await stores.tool_calls.get_by_run("old")
    assert (await stores.runs.get("old")).turn_count == 0
    assert (await stores.threads.get(agent.id, "thread")).turn_count == 0


async def test_cancel_while_announcing_first_tool_stops_the_rest(
    runtime_stores: RuntimeStores,
) -> None:
    calls = [_tool_call("echo"), _tool_call("echo")]
    agent = _agent(FakeLLM([FakeResponse(tool_calls=calls)]))
    announced = []

    class CancelOnFirstCall:
        async def publish(self, channel, event):
            if event["type"] == "tool_call":
                announced.append(event["data"]["tool_call_id"])
                await record_cancelled(runtime_stores, agent.id, "t")

    runs = RunActivities(
        ActivityContext(
            stores=runtime_stores,
            resolve_agent=static_agents({agent.id: agent}),
            event_sink=CancelOnFirstCall(),
        )
    )
    await runs.start_run(StartRunInput(agent.id, "t", "r", 5))
    result = await runs.run_turn(RunTurnInput(agent.id, "t", "r", "turn", 1))
    assert announced == [calls[0].id]
    assert result.stop_reason and not result.tool_calls
    assert await runtime_stores.messages.tool_result_ids(agent.id, "t") == {c.id for c in calls}


async def test_finalization_preserves_the_first_outcome_and_reason(
    runtime_stores: RuntimeStores,
) -> None:
    agent = _agent(FakeLLM([]))
    completed = AsyncMock()
    activities = RunActivities(
        ActivityContext(
            stores=runtime_stores,
            resolve_agent=static_agents({agent.id: agent}),
            run_completion_handler=completed,
        )
    )
    await activities.start_run(StartRunInput(agent.id, "t", "r", 5))
    first = FinalizeRunInput(agent.id, "t", "r", "failed", 0, "first error")
    assert await activities.finalize_run(first)
    retry = FinalizeRunInput(agent.id, "t", "r", "failed", 0, "different error")
    assert await activities.finalize_run(retry)
    await activities.notify_run_completed(retry)
    completed.assert_awaited_once()
    assert completed.await_args is not None
    assert completed.await_args.args[0].stop_reason == "first error"
    assert not await activities.finalize_run(FinalizeRunInput(agent.id, "t", "r", "completed", 0))
    run = await runtime_stores.runs.get("r")
    assert (run.status, run.stop_reason) == (RunStatus.FAILED, "first error")
    await activities.start_run(StartRunInput(agent.id, "t", "next", 5))
    assert not await activities.finalize_run(first)
    assert (await runtime_stores.threads.get(agent.id, "t")).active_run_id == "next"


async def test_interrupted_finalizer_keeps_owner_and_calls_together(
    runtime_stores: RuntimeStores, monkeypatch: pytest.MonkeyPatch
) -> None:
    stores = runtime_stores
    call = _tool_call("echo")
    agent = _agent(FakeLLM([FakeResponse(tool_calls=[call])]))
    runs = RunActivities(
        ActivityContext(stores=stores, resolve_agent=static_agents({agent.id: agent}))
    )
    await runs.start_run(StartRunInput(agent.id, "t", "r", 5))
    await runs.run_turn(RunTurnInput(agent.id, "t", "r", "turn", 1))
    before = await stores.tool_calls.get(call.id)
    transaction = stores.thread_transaction

    @asynccontextmanager
    async def abort(*args, **kwargs):
        async with transaction(*args, **kwargs) as tx:
            yield tx
            raise asyncio.CancelledError

    end = FinalizeRunInput(agent.id, "t", "r", "failed", 1, "worker gone")
    with monkeypatch.context() as patch:
        patch.setattr(stores, "thread_transaction", abort)
        with pytest.raises(asyncio.CancelledError):
            await runs.finalize_run(end)
    assert (await stores.threads.get(agent.id, "t")).active_run_id == "r"
    assert (await stores.runs.get("r")).status == RunStatus.ACTIVE
    assert (await stores.tool_calls.get(call.id)) == before
    assert [m.role for m in await stores.messages.list_for_thread(agent.id, "t")] == ["assistant"]
    await runs.finalize_run(end)
    assert (await stores.runs.get("r")).status == RunStatus.FAILED
    assert (await stores.threads.get(agent.id, "t")).active_run_id is None
    assert [m.role for m in await stores.messages.list_for_thread(agent.id, "t")] == [
        "assistant",
        "tool",
    ]


async def test_cancellation_during_publication_cannot_dispatch_tools_or_close_a_new_sandbox(
    runtime_stores: RuntimeStores,
) -> None:
    stores = runtime_stores
    call = _tool_call("echo")
    agent = _agent(FakeLLM([FakeResponse(tool_calls=[call])]))
    published: list[str] = []

    class CancelOnAnswer:
        async def publish(self, channel: str, event: JSONObject) -> None:
            published.append(str(event["type"]))
            if event["type"] == "assistant_message":
                await record_cancelled(stores, agent.id, "t", expected_run_id="r")

    async def cancel_descendants(target: ApplyThreadCancellationInput) -> bool:
        assert target.run_id == "r"
        assert not (
            await runs.start_run(StartRunInput(agent.id, target.thread_id, "new", 5))
        ).conflict
        return True

    sandboxes = AsyncMock()
    context = ActivityContext(
        stores=stores,
        resolve_agent=static_agents({agent.id: agent}),
        event_sink=CancelOnAnswer(),
        cancel_descendants=cancel_descendants,
        sandboxes=sandboxes,
    )
    runs = RunActivities(context)
    await runs.start_run(StartRunInput(agent.id, "t", "r", 5))
    result = await runs.run_turn(RunTurnInput(agent.id, "t", "r", "turn", 1))
    await ThreadActivities(context).apply_thread_cancellation(
        ApplyThreadCancellationInput(agent.id, "t", "r")
    )
    assert (await stores.threads.get(agent.id, "t")).active_run_id == "new"
    sandboxes.close.assert_not_awaited()
    assert "assistant_message" in published and "tool_call" not in published
    assert result.stop_reason and not result.tool_calls
    assert [m.role for m in await stores.messages.list_for_thread(agent.id, "t")] == [
        "assistant",
        "tool",
    ]


@pytest.mark.parametrize("outcome", ["completed", "failed", "cancelled"])
async def test_cancel_identifies_the_same_run_even_after_its_finalizer(
    runtime_stores: RuntimeStores, outcome: str
) -> None:
    agent = _agent(FakeLLM([]))
    children = AsyncMock()
    context = ActivityContext(
        stores=runtime_stores,
        resolve_agent=static_agents({agent.id: agent}),
        cancel_children=children,
    )
    runs, threads = RunActivities(context), ThreadActivities(context)
    await runs.start_run(StartRunInput(agent.id, "t", "r", 5))
    await runs.finalize_run(FinalizeRunInput(agent.id, "t", "r", outcome, 0))
    terminal = await runtime_stores.runs.get("r")
    await threads.apply_thread_cancellation(ApplyThreadCancellationInput(agent.id, "t", "r"))
    children.assert_awaited_once_with("t")
    assert (await runtime_stores.threads.get(agent.id, "t")).status == ThreadStatus.CANCELLED
    assert await runtime_stores.runs.get("r") == terminal

    await runs.start_run(StartRunInput(agent.id, "t", "next", 5))
    await runs.finalize_run(FinalizeRunInput(agent.id, "t", "next", "completed", 0))
    for stale in ("r", None):
        await threads.apply_thread_cancellation(ApplyThreadCancellationInput(agent.id, "t", stale))
    children.assert_awaited_once()
    assert (await runtime_stores.threads.get(agent.id, "t")).status == ThreadStatus.IDLE


async def test_sandbox_cleanup_rechecks_generation_after_descendant_cleanup(
    runtime_stores: RuntimeStores,
) -> None:
    agent = _agent(FakeLLM([]))
    sandboxes = AsyncMock()

    async def replace_and_stop(target: ApplyThreadCancellationInput) -> bool:
        assert target.run_id == "r"
        assert not (
            await runs.start_run(StartRunInput(agent.id, target.thread_id, "new", 5))
        ).conflict
        assert await record_cancelled(
            runtime_stores, agent.id, target.thread_id, expected_run_id="new"
        )
        return True

    context = ActivityContext(
        stores=runtime_stores,
        resolve_agent=static_agents({agent.id: agent}),
        cancel_descendants=replace_and_stop,
        sandboxes=sandboxes,
    )
    runs = RunActivities(context)
    await runs.start_run(StartRunInput(agent.id, "t", "r", 5))
    await ThreadActivities(context).apply_thread_cancellation(
        ApplyThreadCancellationInput(agent.id, "t", "r")
    )
    assert (await runtime_stores.runs.get("new")).status == RunStatus.CANCELLED
    sandboxes.close.assert_not_awaited()
