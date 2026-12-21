"""A delayed parent tool cannot stop a child delegated by a later turn."""

from dataclasses import replace
from unittest.mock import AsyncMock, Mock

import pytest
from worker_fixtures import context
from test_delegation import invocation

from actant.runtime import (
    AgentRuntime,
    CancellationState,
    SubmissionState,
    admission,
    effects,
    lineage,
)
from actant.runtime.temporal.activities.runs import RunActivities
from actant.runtime.temporal.types import StartRunInput, FinalizeRunInput
from actant.tools.base import ToolResult


@pytest.fixture
async def family(stores, monkeypatch):
    runs = RunActivities(context(stores))
    await runs.start_run(StartRunInput("a", "parent", "run", 3))
    runtime = AgentRuntime(client=Mock(), stores=stores)
    monkeypatch.setattr(runtime, "dispatch_message", AsyncMock(side_effect=lambda item: item))
    opened = await invocation(stores)
    first = await runtime.delegate_message(opened, "b", "child", "initial", opening=True)
    stop = await invocation(stores, "stop")
    return runtime, first, stop


async def finish(stores, call_id):
    async with stores.thread_transaction("a", "parent") as tx:
        record = await tx.tool_calls.get(call_id)
        proof = await effects.lookup(tx, call_id)
    assert proof and await effects.finish(stores, record, proof, ToolResult.ok("done"))


async def test_stale_tool_cannot_select_new_child_work(stores, family):
    runtime, first, stop = family
    runs = RunActivities(context(stores))
    async with stores.thread_transaction("b", "child") as tx:
        row = await tx.receipts.get("inbox", first.request_id)
        assert row
        initial = admission.decode(tx, row).message
    await runs.start_run(StartRunInput("b", "child", "initial", 3, opening=[initial]))
    await runs.finalize_run(FinalizeRunInput("b", "child", "initial", "failed", 0))
    for call in ("call", "stop"):
        await finish(stores, call)
    await runs.finalize_run(FinalizeRunInput("a", "parent", "run", "completed", 0))
    await runs.start_run(StartRunInput("a", "parent", "successor", 3))
    follow = await invocation(stores, "send", "successor", "new-turn")
    saved = await runtime.delegate_message(follow, "b", "child", "next", opening=False)
    with pytest.raises(lineage.LineageConflict):
        await runtime.stop_delegation(stop, "b", "child")
    assert await runtime.message_receipt("b", "child", request_id=saved.request_id) == saved


async def test_stop_includes_all_pending_instructions_once(stores, family):
    runtime, first, stop = family
    next_call = await invocation(stores, "more")
    second = await runtime.delegate_message(next_call, "b", "child", "more", opening=False)
    assert await runtime.stop_delegation(stop, "b", "child") == CancellationState.CONFIRMED
    for request in first, second:
        current = await runtime.message_receipt("b", "child", request_id=request.request_id)
        assert current and current.state == SubmissionState.CANCELLED
    await finish(stores, "stop")
    assert await runtime.stop_delegation(stop, "b", "child") == CancellationState.CONFIRMED


@pytest.mark.parametrize("change", ["token", "operation", "parent", "turn", "link", "reuse"])
async def test_wrong_invocation_cannot_select_work(stores, family, change):
    runtime, first, stop = family
    if change == "link":
        async with stores.thread_transaction("b", "child") as tx:
            row = await tx.receipts.get("parent", first.request_id)
            assert row
            await tx.receipts.put(replace(row, data={**row.data, "thread_id": "other"}))
    elif change == "reuse":
        await runtime.delegate_message(stop, "b", "child", "same operation", opening=False)
    else:
        field = {
            "token": "invocation_token",
            "operation": "operation_id",
            "parent": "thread_id",
            "turn": "turn_id",
        }[change]
        stop = replace(stop, **{field: "other"})
    with pytest.raises(lineage.LineageConflict):
        await runtime.stop_delegation(stop, "b", "child")
    assert await runtime.message_receipt("b", "child", request_id=first.request_id) == first


async def test_one_bad_followup_aborts_the_entire_stop(stores, family):
    runtime, first, stop = family
    second = await runtime.delegate_message(
        await invocation(stores, "more"), "b", "child", "more", opening=False
    )
    async with stores.thread_transaction("b", "child") as tx:
        row = await tx.receipts.get("parent", second.request_id)
        assert row
        await tx.receipts.put(replace(row, data={**row.data, "agent_id": "someone-else"}))
    with pytest.raises(lineage.LineageConflict):
        await runtime.stop_delegation(stop, "b", "child")
    for request in first, second:
        assert (
            await runtime.message_receipt("b", "child", request_id=request.request_id) == request
        )
    async with stores.thread_transaction("a", "parent") as tx:
        assert stop.operation_id
        assert await tx.receipts.get("delegation", stop.operation_id) is None


async def test_lost_commit_response_cannot_extend_selection_or_confirm_newer_work(
    stores, family, monkeypatch
):
    runtime, first, stop = family
    original = runtime.dispatch_thread_stop
    lost = AsyncMock(side_effect=TimeoutError("lost before dispatch"))
    monkeypatch.setattr(runtime, "dispatch_thread_stop", lost)
    with pytest.raises(TimeoutError):
        await runtime.stop_delegation(stop, "b", "child")
    selected = await runtime.message_receipt("b", "child", request_id=first.request_id)
    assert selected and selected.state == SubmissionState.CANCELLED
    monkeypatch.setattr(runtime, "dispatch_thread_stop", original)
    async with stores.thread_transactions([("a", "parent"), ("b", "child")]) as group:
        later = await runtime.admit_message(
            group["b", "child"],
            "later",
            parent=group["a", "parent"],
            parent_thread_id="parent",
            parent_run_id="run",
        )
    await finish(stores, "stop")
    with pytest.raises(ValueError, match="advanced"):
        await runtime.stop_delegation(stop, "b", "child")
    assert await runtime.message_receipt("b", "child", request_id=later.request_id) == later


async def test_child_stop_operation_cannot_be_used_to_send_or_retarget(stores, family):
    runtime, _, stop = family
    assert await runtime.stop_delegation(stop, "b", "child") == CancellationState.CONFIRMED
    with pytest.raises(lineage.LineageConflict):
        await runtime.delegate_message(stop, "b", "other", "wrong", opening=True)
    with pytest.raises(lineage.LineageConflict):
        await runtime.stop_delegation(stop, "b", "other")
    with pytest.raises(KeyError):
        await stores.threads.get("b", "other")


async def test_a_live_child_stop_waits_for_cleanup_after_delivery(stores, family):
    from temporalio.testing import ActivityEnvironment

    runtime, first, stop = family
    runs = RunActivities(context(stores))
    async with stores.thread_transaction("b", "child") as tx:
        row = await tx.receipts.get("inbox", first.request_id)
        assert row
        initial = admission.decode(tx, row).message
    env = ActivityEnvironment()
    env.info = replace(
        env.info,
        workflow_id=runtime._workflow_id("b", "child"),
        workflow_run_id="execution",
        task_queue=runtime.config.task_queue,
        namespace=runtime.config.namespace,
    )
    await env.run(runs.start_run, StartRunInput("b", "child", "running", 3, opening=[initial]))
    second = await runtime.delegate_message(
        await invocation(stores, "more"), "b", "child", "more", opening=False
    )
    handle = runtime.client.get_workflow_handle.return_value
    handle.execute_update = AsyncMock(return_value=True)
    handle.cancel = AsyncMock()
    assert await runtime.stop_delegation(stop, "b", "child") == CancellationState.ACCEPTED
    assert await runtime.stop_delegation(stop, "b", "child") == CancellationState.ACCEPTED
    handle.cancel.assert_awaited_once()
    queued = await runtime.message_receipt("b", "child", request_id=second.request_id)
    assert queued and queued.state == SubmissionState.CANCELLED
