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


async def invocation(stores, call_id="call", run="run", turn="turn"):
    record = ToolCallRecord(
        call_id, "group", run, "a", "parent", turn, 1, "task", {}, ToolCallStatus.RUNNING
    )
    await stores.tool_calls.save(record)
    effect = await effects.claim(
        stores, record, expected=record.status, attempt=1, retry_safe=False, interrupted="unknown"
    )
    assert effect and await effects.begin(stores, record, effect)
    return CallContext(
        "a",
        "parent",
        run,
        call_id,
        turn,
        operation_id=effect.operation_id,
        invocation_token=effect.token,
    )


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
        replace(ctx, invocation_token=None),
        replace(ctx, invocation_token="wrong"),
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


@pytest.mark.parametrize("change", ["turn", "call", "position", "owner", "new-parent", "control"])
async def test_explicit_followup_requires_a_verified_previous_opening(stores, setup, change):
    from actant.runtime import admission
    from actant.runtime.temporal.types import FinalizeRunInput
    from actant.tools.base import ToolResult

    runtime, ctx = setup
    original = await runtime.delegate_message(ctx, "a", "child", "do it", opening=True)
    async with stores.thread_transaction("a", "child") as tx:
        row = await tx.receipts.get("inbox", original.request_id)
        assert row
        opening = admission.decode(tx, row).message
    runs = RunActivities(context(stores))
    await runs.start_run(StartRunInput("a", "child", "child-run", 3, opening=[opening]))
    await runs.finalize_run(FinalizeRunInput("a", "child", "child-run", "failed", 0))
    new = change == "new-parent"
    if new:
        async with stores.thread_transaction("a", "parent") as tx:
            effect = await effects.lookup(tx, "call")
            assert effect
            record = await tx.tool_calls.get("call")
        await effects.finish(stores, record, effect, ToolResult.ok("done"))
        await runs.finalize_run(FinalizeRunInput("a", "parent", "run", "completed", 0))
        await runs.start_run(StartRunInput("a", "parent", "next", 3))
    follow = await invocation(stores, "update", "next" if new else "run", "new-turn")
    if change not in ("control", "new-parent"):
        async with stores.thread_transaction("a", "child") as tx:
            if change in ("turn", "call"):
                thread = await tx.threads.get("a", "child")
                field = "parent_turn_id" if change == "turn" else "parent_tool_call_id"
                setattr(thread, field, "wrong")
                await tx.threads.update(thread)
            elif change == "position":
                link = await tx.receipts.get("lineage", "child-run")
                assert link
                await tx.receipts.put(replace(link, position=99))
            else:
                owner = await tx.receipts.get("generation", "child-run")
                assert owner
                await tx.receipts.put(replace(owner, data={**owner.data, "number": 42}))
        with pytest.raises(lineage.LineageConflict):
            await runtime.delegate_message(follow, "a", "child", "more", opening=False)
        async with stores.thread_transaction("a", "parent") as tx:
            assert follow.operation_id
            assert not await tx.receipts.get("delegation", follow.operation_id)
        return
    receipt = await runtime.delegate_message(follow, "a", "child", "more", opening=False)
    assert await runtime.delegate_message(follow, "a", "child", "more", opening=False) == receipt
    async with stores.thread_transaction("a", "child") as tx:
        link = await lineage.read(tx, "parent", receipt.request_id)
        assert link and link.run_id == follow.run_id
        expected = follow if new else ctx
        assert (link.turn_id, link.tool_call_id) == (expected.turn_id, expected.tool_call_id)
        assert link.matches(await tx.threads.get("a", "child"))


@pytest.mark.parametrize("field", ["run_id", "tool_call_id", "position"])
async def test_recovery_requires_the_same_child_parent_link(stores, setup, field, monkeypatch):
    runtime, ctx = setup
    receipt = await runtime.delegate_message(ctx, "b", "child", "work", opening=True)
    async with stores.thread_transaction("b", "child") as tx:
        row = await tx.receipts.get("parent", receipt.request_id)
        assert row
        damaged = (
            replace(row, position=44)
            if field == "position"
            else replace(row, data={**row.data, field: "wrong"})
        )
        await tx.receipts.put(damaged)
    dispatch = AsyncMock()
    monkeypatch.setattr(runtime, "dispatch_message", dispatch)
    with pytest.raises(lineage.LineageConflict):
        await runtime.delegate_message(ctx, "b", "child", "work", opening=True)
    dispatch.assert_not_awaited()


async def test_application_write_requires_the_verified_tool_attempt_inside_its_lock(stores, setup):
    from actant.runtime import require_invocation, stops
    from actant.runtime.tool_grants import Grant, remember_admission

    _, ctx = setup
    async with stores.thread_transaction("a", "parent") as tx:
        record = await require_invocation(tx, ctx)
        assert record.name == "task"
        for other in (
            replace(ctx, agent_id="other"),
            replace(ctx, thread_id="other"),
            replace(ctx, turn_id="later"),
            replace(ctx, invocation_token="stale"),
            replace(ctx, operation_id="other"),
            replace(ctx, admitted_arguments="wrong"),
        ):
            with pytest.raises(lineage.LineageConflict):
                await require_invocation(tx, other)
        await remember_admission(tx, record.id, Grant("contract", "arguments"))
        with pytest.raises(lineage.LineageConflict, match="admission"):
            await require_invocation(tx, ctx)
        approved = replace(ctx, admitted_arguments="arguments")
        assert await require_invocation(tx, approved) == record
        await stops.select(tx, operation_id="halt", request_id=None, scope="", workflow_id="w")
        with pytest.raises(lineage.LineageConflict):
            await require_invocation(tx, approved)
