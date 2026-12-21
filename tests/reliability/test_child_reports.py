"""A child's delayed result cannot wake a different, held, or cancelled parent."""

from dataclasses import replace
from unittest.mock import AsyncMock, Mock

import pytest
from worker_fixtures import context

from actant.runtime import AgentRuntime, accepted_message, lineage, stops
from actant.runtime.completion import RunCompletion
from actant.runtime.reports import ReportState
from actant.runtime.temporal.activities.runs import RunActivities
from actant.runtime.temporal.types import FinalizeRunInput, RunTurnInput, StartRunInput


@pytest.fixture
async def family(stores, monkeypatch):
    runtime = AgentRuntime(client=Mock(), stores=stores)
    monkeypatch.setattr(
        runtime, "dispatch_message", AsyncMock(side_effect=lambda receipt: receipt)
    )
    runs = RunActivities(context(stores))
    await runs.start_run(StartRunInput("a", "parent", "owner", 5))
    async with stores.thread_transactions([("a", "child"), ("a", "parent")]) as group:
        child = group[("a", "child")]
        await runtime.admit_message(
            child,
            "do",
            key="task",
            parent=group[("a", "parent")],
            parent_thread_id="parent",
            parent_run_id="owner",
        )
        accepted = await accepted_message(child, "task")
        assert accepted
        opening = [accepted[1]]
    await runs.start_run(
        StartRunInput("a", "child", "child-run", 5, parent_thread_id="parent", opening=opening)
    )
    await runs.run_turn(RunTurnInput("a", "child", "child-run", "answer", 1, new_messages=opening))
    await runs.finalize_run(FinalizeRunInput("a", "child", "child-run", "completed", 1))
    return runtime, runs, RunCompletion("a", "child", "child-run", "completed")


async def test_child_answer_requires_exact_completion_and_both_owners(stores, family):
    runtime, runs, event = family
    report = await runtime.child_report("a", "parent", event)
    assert report.state == ReportState.READY and report.summary == "ok"
    with pytest.raises(ValueError, match="outcome"):
        await runtime.child_report("a", "parent", replace(event, outcome="failed"))
    with pytest.raises(lineage.LineageConflict):
        await runtime.child_report("other", "parent", event)
    async with stores.thread_transaction("a", "parent") as tx:
        await stops.select(tx, operation_id="stop", request_id=None, workflow_id="w", scope="q")
    assert (await runtime.child_report("a", "parent", event)).state == ReportState.CLOSED


@pytest.mark.parametrize("target", ["parent", "child"])
async def test_child_answer_rejects_a_superseded_party(stores, family, target):
    runtime, runs, event = family
    if target == "parent":
        await runs.finalize_run(FinalizeRunInput("a", "parent", "owner", "completed", 0))
    await runs.start_run(StartRunInput("a", target, "next", 5))
    assert (await runtime.child_report("a", "parent", event)).state == ReportState.SUPERSEDED


@pytest.mark.parametrize(
    "timing", ["active", "idle", "exhausted", "failed", "stopped", "replaced"]
)
async def test_recheck_after_harvest_and_route_exactly_once(stores, family, timing):
    import asyncio
    from actant.runtime import notes

    runtime, runs, event = family
    assert (await runtime.child_report("a", "parent", event)).state == ReportState.READY
    if timing == "stopped":
        async with stores.thread_transaction("a", "parent") as tx:
            await stops.select(
                tx, operation_id="stop", request_id=None, workflow_id="w", scope="q"
            )
    elif timing != "active":
        outcome = "completed" if timing in ("idle", "replaced") else timing
        await runs.finalize_run(FinalizeRunInput("a", "parent", "owner", outcome, 0))
        if timing == "replaced":
            await runs.start_run(StartRunInput("a", "parent", "next", 3))
    states = await asyncio.gather(
        *(runtime.report_child("a", "parent", event, f"reply-{i}", tag="report") for i in range(3))
    )
    expected = {
        "active": "pending",
        "idle": "queued",
        "failed": "passive",
        "exhausted": "passive",
        "stopped": "closed",
        "replaced": "superseded",
    }
    assert set(states) == {expected[timing]}
    if timing == "active":
        await runs.finalize_run(FinalizeRunInput("a", "parent", "owner", "completed", 0))
    async with stores.thread_transaction("a", "parent") as tx:
        pending = await tx.receipts.ordered("inbox", state="accepted")
        assert len(pending) == int(timing in ("active", "idle"))
        assert len(await tx.receipts.ordered("note")) == int(timing not in ("stopped", "replaced"))
        if timing in ("failed", "exhausted"):
            rows = await tx.messages.list_for_thread("a", "parent")
            assert len(rows) == 1 and rows[0].tag == "report"
        assert not await notes.pending_notes(tx)
    assert runtime.dispatch_message.await_count == int(timing == "idle")


async def test_report_wake_reply_loss_cannot_create_a_second_message(stores, family):
    runtime, runs, event = family
    await runs.finalize_run(FinalizeRunInput("a", "parent", "owner", "completed", 0))
    runtime.dispatch_message.side_effect = TimeoutError
    with pytest.raises(TimeoutError):
        await runtime.report_child("a", "parent", event, "once", tag="report")
    assert (
        await runtime.report_child("a", "parent", event, "twice", tag="report")
        == ReportState.QUEUED
    )
    async with stores.thread_transaction("a", "parent") as tx:
        [wake] = await tx.receipts.ordered("inbox", state="accepted")
        assert wake.data["message"]["content"] == "once"


@pytest.mark.parametrize("mix_user", [False, True])
async def test_late_sibling_may_follow_only_an_automatic_continuation(stores, family, mix_user):
    from actant.runtime import admission

    runtime, runs, event = family
    async with stores.thread_transactions([("a", "sibling"), ("a", "parent")]) as group:
        sibling = group[("a", "sibling")]
        await runtime.admit_message(
            sibling,
            "second",
            key="other",
            parent=group[("a", "parent")],
            parent_thread_id="parent",
            parent_run_id="owner",
        )
        opening = await accepted_message(sibling, "other")
        assert opening
    await runs.start_run(
        StartRunInput("a", "sibling", "slow", 5, parent_thread_id="parent", opening=[opening[1]])
    )
    await runs.finalize_run(FinalizeRunInput("a", "parent", "owner", "completed", 0))
    await runtime.report_child("a", "parent", event, "first", tag="report")
    async with stores.thread_transaction("a", "parent") as tx:
        if mix_user:
            await runtime.admit_message(tx, "unrelated")
        wake = [
            admission.decode(tx, r).message
            for r in await tx.receipts.ordered("inbox", state="accepted")
        ]
    await runs.start_run(StartRunInput("a", "parent", "auto", 5, opening=wake))
    await RunActivities(context(stores)).run_turn(
        RunTurnInput("a", "sibling", "slow", "response", 1, new_messages=[opening[1]])
    )
    await runs.finalize_run(FinalizeRunInput("a", "sibling", "slow", "completed", 1))
    async with stores.thread_transaction("a", "sibling") as tx:
        assert not await tx.receipts.ordered("inbox", state="accepted")
    async with stores.thread_transaction("a", "parent") as tx:
        chain = await tx.receipts.get("reply_chain", "auto")
        assert bool(chain) is (not mix_user)
    other = RunCompletion("a", "sibling", "slow", "completed")
    assert (await runtime.child_report("a", "parent", other)).state == (
        ReportState.SUPERSEDED if mix_user else ReportState.READY
    )
    if not mix_user:
        async with stores.thread_transaction("a", "parent") as tx:
            with pytest.raises(ValueError, match="claim"):
                await stops.select(
                    tx, operation_id="now", request_id=None, workflow_id="w", scope="q"
                )
            await stops.select(
                tx,
                operation_id="now",
                request_id=None,
                workflow_id=runtime._workflow_id("a", "parent"),
                scope=runtime._scope,
            )
        assert (await runtime.child_report("a", "parent", other)).state == ReportState.CLOSED


@pytest.mark.parametrize("independent", [True, False])
async def test_automatic_continuation_retains_responsibility_for_queued_children(
    stores, family, independent
):
    from actant.runtime import admission, descendants
    from actant.runtime.cancellation import record_cancelled

    runtime, runs, event = family
    async with stores.thread_transactions([("a", "other"), ("a", "parent")]) as group:
        request = await runtime.admit_message(
            group[("a", "other")],
            "queued",
            parent=group[("a", "parent")],
            parent_thread_id="parent",
        )
    await runs.finalize_run(FinalizeRunInput("a", "parent", "owner", "completed", 0))
    await runtime.report_child("a", "parent", event, "first", tag="report")
    async with stores.thread_transaction("a", "parent") as tx:
        if independent:
            await runtime.admit_message(tx, "next task")
        opening = [
            admission.decode(tx, r).message
            for r in await tx.receipts.ordered("inbox", state="accepted")
        ]
    await runs.start_run(StartRunInput("a", "parent", "auto", 4, opening=opening))
    if not independent:
        follow = await runtime.submit_message(
            "a", "other", "more", parent_thread_id="parent", parent_run_id="auto"
        )
        assert follow.position == 2
    assert await record_cancelled(stores, "a", "parent", expected_run_id="auto")
    async with stores.thread_transaction("a", "parent") as tx:
        parent = await descendants.observe(tx, await tx.threads.get("a", "parent"))
    child = await stores.threads.get("a", "other")
    selected = await descendants.select_child(
        stores,
        parent,
        parent,
        child,
        scope=runtime._scope,
        workflow_id=request.workflow_id,
        unique_parent=True,
    )
    assert selected.complete
    async with stores.thread_transaction("a", "other") as tx:
        pending = await tx.receipts.ordered("inbox", state="accepted")
        assert len(pending) == int(independent)


@pytest.mark.parametrize(
    "change",
    [
        "completion_position",
        "completion_scope",
        "link",
        "admission",
        "child_owner",
        "parent_owner",
        "child_generation",
        "parent_generation",
        "projection",
        "parent_active",
    ],
)
async def test_unverified_report_does_not_disclose_or_publish_an_answer(stores, family, change):
    runtime, _, event = family
    subject = "parent" if change.startswith("parent_") else "child"
    run = "owner" if subject == "parent" else "child-run"
    async with stores.thread_transaction("a", subject) as tx:
        if change in {"projection", "parent_active"}:
            thread = await tx.threads.get("a", subject)
            if change == "projection":
                thread.parent_tool_call_id = "another"
            else:
                thread.active_run_id = "another"
            await tx.threads.update(thread)
        elif change == "admission":
            [original] = await tx.receipts.ordered("parent")
            await tx.receipts.put(
                replace(original, data={**original.data, "agent_id": "unrelated"})
            )
        elif change in {"completion_position", "completion_scope", "link"}:
            row = await tx.receipts.get("lineage" if change == "link" else "completion", run)
            assert row
            await tx.receipts.put(
                replace(row, scope="other")
                if change == "completion_scope"
                else replace(row, position=row.position + 1)
            )
        else:
            current = change.endswith("_owner")
            row = (
                await tx.receipts.get("owner", "current")
                if current
                else await tx.receipts.get("generation", run)
            )
            assert row
            await tx.receipts.put(replace(row, data={**row.data, "execution_id": "other"}))
    report = await runtime.child_report("a", "parent", event)
    assert report.state == ReportState.UNVERIFIED and not report.summary
    assert (
        await runtime.report_child("a", "parent", event, "unexpected", tag="report")
        == ReportState.UNVERIFIED
    )
    async with stores.thread_transaction("a", "parent") as tx:
        assert not await tx.receipts.ordered("note")
        assert not await tx.receipts.ordered("inbox")
    async with stores.thread_transaction("a", "child") as tx:
        assert not await tx.receipts.ordered("report")
    runtime.dispatch_message.assert_not_awaited()


@pytest.mark.parametrize("target", ["child", "parent"])
@pytest.mark.parametrize("problem", ["number", "active", "missing"])
async def test_inconsistent_projection_is_not_proof_of_a_successor(
    stores, family, monkeypatch, target, problem
):
    from actant.runtime import reports

    runtime, _, event = family
    async with stores.thread_transaction("a", target) as tx:
        old = await tx.receipts.get("owner", "current")
        assert old
        thread = await tx.threads.get("a", target)
        original = replace(thread)
        if problem == "number":
            await tx.receipts.put(replace(old, data={**old.data, "number": 42}))
        if problem == "active":
            thread.active_run_id = "unexpected" if target == "child" else None
            await tx.threads.update(thread)
    read = reports.current
    if problem == "missing":

        async def gone(tx):
            return None if tx.thread_id == target else await read(tx)

        monkeypatch.setattr(reports, "current", gone)
    result = await runtime.child_report("a", "parent", event)
    assert result.state == ReportState.UNVERIFIED and not result.summary
    assert (
        await runtime.report_child("a", "parent", event, "ignore", tag="report")
        == ReportState.UNVERIFIED
    )
    async with stores.thread_transaction("a", "child") as tx:
        assert not await tx.receipts.ordered("report")
    runtime.dispatch_message.assert_not_awaited()

    monkeypatch.setattr(reports, "current", read)
    async with stores.thread_transaction("a", target) as tx:
        await tx.receipts.put(old)
        await tx.threads.update(original)
    assert (await runtime.child_report("a", "parent", event)).summary == "ok"
    for _ in range(2):
        assert (
            await runtime.report_child("a", "parent", event, "ok", tag="report")
            == ReportState.PENDING
        )
    async with stores.thread_transaction("a", "parent") as tx:
        assert len(await tx.receipts.ordered("note")) == 1


@pytest.mark.parametrize(
    ("state", "key"),
    [
        ("queued", "expected"),
        ("queued", "wrong"),
        ("pending", None),
        ("passive", ""),
        ("ready", None),
        ("closed", "wrong"),
        ("superseded", "wrong"),
        ("future", None),
    ],
)
async def test_damaged_delivery_never_earns_an_acknowledgement(stores, family, state, key):
    from actant.runtime.interfaces.receipts import Receipt

    runtime, _, event = family
    if key == "expected":
        from actant.runtime import admission

        key = "reply/" + admission.operation_id("a", "child", event.run_id)
    row = Receipt("report", event.run_id, {"key": key}, state=state)
    async with stores.thread_transaction("a", "child") as tx:
        await tx.receipts.put(row)
    assert (await runtime.child_report("a", "parent", event)).state == ReportState.UNVERIFIED
    assert (
        await runtime.report_child("a", "parent", event, "ignore", tag="report")
        == ReportState.UNVERIFIED
    )
    async with stores.thread_transaction("a", "child") as tx:
        assert await tx.receipts.get("report", event.run_id) == row
    async with stores.thread_transaction("a", "parent") as tx:
        assert not await tx.receipts.ordered("note")
    runtime.dispatch_message.assert_not_awaited()


@pytest.mark.parametrize("kind", ["parent", "lineage"])
@pytest.mark.parametrize("value", [True, "1", 1.0])
async def test_an_ambiguous_link_cannot_publish_a_report(stores, family, kind, value):
    runtime, _, event = family
    async with stores.thread_transaction("a", "child") as tx:
        [row] = await tx.receipts.ordered(kind)
        await tx.receipts.put(replace(row, data={**row.data, "generation": value}))
    assert (await runtime.child_report("a", "parent", event)).state == ReportState.UNVERIFIED
    assert (
        await runtime.report_child("a", "parent", event, "unexpected", tag="report")
    ) == ReportState.UNVERIFIED
    async with stores.thread_transaction("a", "child") as tx:
        assert not await tx.receipts.ordered("report")
        await tx.receipts.put(row)
    assert (await runtime.child_report("a", "parent", event)).state == ReportState.READY
