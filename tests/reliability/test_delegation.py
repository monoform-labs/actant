"""Child admission races a parent stop, lost dispatch and a second choice of child."""

from dataclasses import replace
from unittest.mock import AsyncMock, Mock

import pytest
from worker_fixtures import context

from actant.runtime import AgentRuntime, MessageConflict, effects, lineage
from actant.runtime.cancellation import record_cancelled
from actant.runtime.temporal.activities.runs import RunActivities
from actant.runtime.temporal.types import StartRunInput
from actant.tools.base import CallContext
from actant.tools.calls import ToolCallRecord, ToolCallStatus


async def invocation(stores, call_id="call"):
    record = ToolCallRecord(
        call_id, "group", "run", "a", "parent", "turn", 1, "task", {}, ToolCallStatus.RUNNING
    )
    await stores.tool_calls.save(record)
    effect = await effects.claim(
        stores, record, expected=record.status, attempt=1, retry_safe=False, interrupted="unknown"
    )
    assert effect and await effects.begin(stores, record, effect)
    return CallContext("a", "parent", "run", call_id, "turn", operation_id=effect.operation_id)


@pytest.fixture
async def setup(stores, monkeypatch):
    await RunActivities(context(stores)).start_run(StartRunInput("a", "parent", "run", 3))
    runtime = AgentRuntime(client=Mock(), stores=stores)
    monkeypatch.setattr(
        runtime, "dispatch_message", AsyncMock(side_effect=lambda receipt: receipt)
    )
    return runtime, await invocation(stores)


async def test_one_call_cannot_address_two_children_even_on_retry(stores, setup):
    runtime, ctx = setup
    issue = runtime.delegate_message
    first = await issue(ctx, "b", "child", "one", opening=True)
    async with stores.thread_transaction("b", "child") as tx:
        assert await lineage.read(tx, "parent", first.request_id) == lineage.Parent(
            "parent", "a", "run", 1, "turn", "call"
        )
    assert await issue(ctx, "b", "child", "one", opening=True) == first
    with pytest.raises(MessageConflict):
        await issue(ctx, "b", "child", "two", opening=True)
    with pytest.raises(lineage.LineageConflict):
        await issue(ctx, "b", "another", "one", opening=True)
    with pytest.raises(KeyError):
        await stores.threads.get("b", "another")
    other = await invocation(stores, "call-2")
    follow = await issue(other, "b", "child", "two", opening=False)
    assert follow.position == 2
    assert await record_cancelled(stores, "a", "parent", expected_run_id="run")
    assert await issue(ctx, "b", "child", "one", opening=True) == first


async def test_delayed_spawn_needs_its_original_invocation(stores, setup):
    runtime, ctx = setup
    for changed in [
        replace(ctx, turn_id="wrong"),
        replace(ctx, operation_id="wrong"),
        replace(ctx, run_id="wrong"),
    ]:
        with pytest.raises(lineage.LineageConflict):
            await runtime.delegate_message(changed, "b", "child", "one", opening=True)
    with pytest.raises(lineage.LineageConflict):
        await runtime.delegate_message(ctx, "b", "child", "one", opening=False)
    assert await record_cancelled(stores, "a", "parent", expected_run_id="run")
    with pytest.raises(lineage.LineageConflict):
        await runtime.delegate_message(ctx, "b", "child", "one", opening=True)
    with pytest.raises(KeyError):
        await stores.threads.get("b", "child")


async def test_recover_only_a_matching_delegation_after_the_wake_reply_was_lost(
    stores, setup, monkeypatch
):
    runtime, ctx = setup
    monkeypatch.setattr(runtime, "dispatch_message", AsyncMock(side_effect=TimeoutError))
    first = await runtime.delegate_message(ctx, "b", "child", "one", opening=True)
    assert await runtime.message_receipt("b", "child", request_id=first.request_id) == first
    with pytest.raises(MessageConflict):
        await runtime.delegate_message(ctx, "b", "child", "different", opening=True)
    with pytest.raises(lineage.LineageConflict):
        await runtime.delegate_message(ctx, "c", "child", "one", opening=True)
    assert await record_cancelled(stores, "a", "parent", expected_run_id="run")
    assert await runtime.delegate_message(ctx, "b", "child", "one", opening=True) == first


async def test_stop_selection_fences_only_the_targeted_parent_before_rpc(stores, setup):
    from actant.runtime import stops

    runtime, ctx = setup
    async with stores.thread_transaction("a", "parent") as tx:
        await stops.select(
            tx, operation_id="stop", request_id=None, workflow_id="workflow", scope="queue"
        )
        successor = await runtime.admit_message(tx, "next")
    assert (await stores.threads.get("a", "parent")).active_run_id == "run"
    with pytest.raises(lineage.LineageConflict, match="stopped"):
        await runtime.delegate_message(ctx, "b", "child", "one", opening=True)
    assert (
        await runtime.message_receipt("a", "parent", request_id=successor.request_id) == successor
    )
