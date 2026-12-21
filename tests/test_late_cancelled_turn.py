"""A cancelled workflow's surviving model activity must not poison its next run."""

import asyncio
from contextlib import asynccontextmanager

import pytest
from runtime_fixtures import static_agents
from test_workflow_thread import _RecordingEvents, _agent, _tool_call

from actant.llm.providers.fake import FakeLLM, FakeResponse
from actant.llm.providers.openai import OpenAIProvider
from actant.runtime.cancellation import record_cancelled
from actant.runtime.stores import RuntimeStores
from actant.runtime.temporal.activities.context import ActivityContext
from actant.runtime.temporal.activities.runs import RunActivities
from actant.runtime.temporal.types import (
    FinalizeRunInput,
    RunTurnInput,
    StartRunInput,
)
from actant.runtime.types.threads import RunStatus, ThreadStatus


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
        await stores.runs.finish("old", RunStatus.CANCELLED)
        await record_cancelled(stores, agent.id, "thread")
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
        await record_cancelled(stores, agent.id, "thread")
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
