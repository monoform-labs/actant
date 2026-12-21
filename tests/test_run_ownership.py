"""A new execution may retire a proven orphan. A live or unverifiable owner wins."""

import asyncio

import pytest
from runtime_fixtures import running_runtime, static_agents
from temporalio.client import WorkflowFailureError
from temporalio.exceptions import ApplicationError, TerminatedError
from test_workflow_cancel_finalization import _ParkTool
from test_workflow_thread import _agent, _tool_call

from actant.llm.providers.fake import FakeLLM, FakeResponse
from actant.runtime.stores import RuntimeStores
from actant.runtime.temporal.activities import ActivityContext
from actant.runtime.temporal.activities.runs import RunActivities
from actant.runtime.temporal.ownership import execution_id
from actant.runtime.temporal.types import (
    FinalizeRunInput,
    InboundMessage,
    StartRunInput,
    ThreadInput,
)
from actant.runtime.temporal.workflow import AgentThreadWorkflow
from actant.runtime.types.threads import RunStatus, ThreadStatus
from actant.tools.calls import ToolCallStatus


async def test_replacement_closes_the_terminated_owners_calls_before_its_own_input(
    runtime_stores: RuntimeStores,
) -> None:
    call = _tool_call("park")
    model = FakeLLM(
        [FakeResponse(tool_calls=[call]), FakeResponse(text="second"), FakeResponse(text="third")]
    )
    agent = _agent(model, [_ParkTool()])
    context = ActivityContext(
        stores=runtime_stores, resolve_agent=static_agents({agent.id: agent})
    )
    async with running_runtime(context) as runtime:
        workflow_id = await runtime.send_message(agent.id, "t", "first")
        client = runtime.client
        original = client.get_workflow_handle(workflow_id)
        async with asyncio.timeout(15):
            while True:
                pending = await runtime_stores.tool_calls.get_open_for_thread(agent.id, "t")
                if pending and pending[0].status == ToolCallStatus.WAITING:
                    break
                await asyncio.sleep(0.02)
        [owner] = await runtime_stores.runs.list_for_thread(agent.id, "t")
        assert execution_id(owner.id) == (await original.describe()).run_id

        # An execution with a different workflow ID cannot steal this live thread.
        contender = await client.start_workflow(
            AgentThreadWorkflow.run,
            ThreadInput(agent.id, "t", 3),
            id="another-workflow",
            task_queue=runtime.config.task_queue,
            start_signal="inbound",
            start_signal_args=[InboundMessage("collision")],
        )
        with pytest.raises(WorkflowFailureError) as conflict:
            await asyncio.wait_for(contender.result(), 15)
        assert isinstance(conflict.value.cause, ApplicationError)
        assert conflict.value.cause.type == "RunOwnershipConflict"
        assert await runtime_stores.runs.list_for_thread(agent.id, "t") == [owner]
        assert (await runtime_stores.tool_calls.get(call.id)).status == ToolCallStatus.WAITING

        await original.terminate(reason="test a hard stop without finalization")
        with pytest.raises(WorkflowFailureError) as stopped:
            await asyncio.wait_for(original.result(), 15)
        assert isinstance(stopped.value.cause, TerminatedError)
        for text in ("next", "last"):
            assert await runtime.send_message(agent.id, "t", text) == workflow_id
            result = await asyncio.wait_for(client.get_workflow_handle(workflow_id).result(), 15)
            assert result == "stopped"

    previous = await runtime_stores.runs.get(owner.id)
    assert previous.status == RunStatus.FAILED and "closed" in (previous.stop_reason or "")
    assert (await runtime_stores.tool_calls.get(call.id)).status == ToolCallStatus.FAILED
    rows = await runtime_stores.messages.list_for_thread(agent.id, "t")
    assert [m.role for m in rows] == [
        "user",
        "assistant",
        "tool",
        "user",
        "assistant",
        "user",
        "assistant",
    ]
    assert rows[2].tool_call_id == call.id
    assert [m.content for m in rows if m.role == "user"] == ["first", "next", "last"]
    assert [m.role for m in model.calls[1][1]] == ["user", "assistant", "tool", "user"]
    assert (
        len({execution_id(r.id) for r in await runtime_stores.runs.list_for_thread(agent.id, "t")})
        == 3
    )


async def test_start_cannot_reopen_a_finished_run_or_replace_an_unverified_owner(
    runtime_stores: RuntimeStores,
) -> None:
    agent = _agent(FakeLLM([]))
    runs = RunActivities(
        ActivityContext(stores=runtime_stores, resolve_agent=static_agents({agent.id: agent}))
    )
    start = StartRunInput(agent.id, "t", "local", 3)
    assert await runs.start_run(start) == await runs.start_run(start)
    blocked = await runs.start_run(StartRunInput(agent.id, "t", "other", 3))
    assert blocked.conflict and blocked.error
    [owner] = await runtime_stores.runs.list_for_thread(agent.id, "t")
    assert owner.id == "local"
    await runs.finalize_run(FinalizeRunInput(agent.id, "t", "local", "completed", 0))
    assert (await runs.start_run(start)).conflict
    assert (await runtime_stores.threads.get(agent.id, "t")).status == ThreadStatus.IDLE
    assert (await runtime_stores.runs.get("local")).status == RunStatus.IDLE


async def test_slow_definition_cannot_claim_a_thread_after_another_run_finished(
    runtime_stores: RuntimeStores,
) -> None:
    agent = _agent(FakeLLM([]))
    entered, release = asyncio.Event(), asyncio.Event()

    async def slow(agent_id: str, thread_id: str):
        entered.set()
        await asyncio.wait_for(release.wait(), 5)
        return agent

    runs = RunActivities(
        ActivityContext(stores=runtime_stores, resolve_agent=static_agents({agent.id: agent}))
    )
    await runs.start_run(StartRunInput(agent.id, "t", "old", 3))
    await runs.finalize_run(FinalizeRunInput(agent.id, "t", "old", "completed", 0))
    delayed = RunActivities(ActivityContext(stores=runtime_stores, resolve_agent=slow))
    task = asyncio.create_task(delayed.start_run(StartRunInput(agent.id, "t", "late", 3)))
    try:
        await asyncio.wait_for(entered.wait(), 5)
        await runs.start_run(StartRunInput(agent.id, "t", "new", 3))
        await runs.finalize_run(FinalizeRunInput(agent.id, "t", "new", "completed", 0))
    finally:
        release.set()
        result = await asyncio.wait_for(task, 5)
    assert result.conflict
    assert await runtime_stores.runs.latest_id(agent.id, "t") == "new"
    assert (await runtime_stores.threads.get(agent.id, "t")).active_run_id is None
