"""Inbox interleaving cannot give a delegated run another admission's work."""

import asyncio
from dataclasses import replace

import pytest
from temporalio import activity
from temporalio.client import WorkflowExecutionStatus
from temporalio.worker import Replayer
from worker_fixtures import PausedModel, context, transcript, wait, worker

from actant.runtime import accepted_message, lineage
from actant.runtime.completion import RunCompletion
from actant.runtime.reports import ReportState
from actant.runtime.temporal.activities.runs import RunActivities
from actant.runtime.temporal.types import RunTurnInput, StartRunInput, TurnResult
from actant.runtime.temporal.workflow import AgentThreadWorkflow


@pytest.mark.parametrize("related", [True, False])
async def test_delegated_run_interleaves_only_the_same_opening_authority(stores, related):
    model = PausedModel()
    ctx = context(stores, model)
    runs = RunActivities(ctx)
    await runs.start_run(StartRunInput("a", "root", "r", 4))

    @activity.defn(name="run_turn")
    async def run_turn(payload: RunTurnInput) -> TurnResult:
        result = await runs.run_turn(payload)
        return replace(result, reminded=True) if payload.turn_index == 1 else result

    async with worker(ctx, replace=[run_turn], interleave_inbox=True) as (runtime, _):
        opening = await runtime.submit_message(
            "a", "t", "child", parent_thread_id="root", key="first"
        )
        try:
            await wait(model.entered[0])
            desc = await runtime.client.get_workflow_handle(opening.workflow_id).describe()
            first = runtime.client.get_workflow_handle(opening.workflow_id, run_id=desc.run_id)
            await runtime.submit_message(
                "a", "t", "another", parent_thread_id="root" if related else None, key="second"
            )
            model.release_all()
            await asyncio.wait_for(first.result(), 15)
            if not related:
                assert (await first.describe()).status == WorkflowExecutionStatus.CONTINUED_AS_NEW
            await Replayer(workflows=[AgentThreadWorkflow]).replay_workflow(
                await first.fetch_history()
            )
        finally:
            model.release_all()
    async with stores.thread_transaction("a", "t") as tx:
        initial = await accepted_message(tx, "first")
        later = await accepted_message(tx, "second")
        assert initial and initial[0].run_id and initial[0].state == "completed"
        assert later and later[0].run_id and later[0].state == "completed"
        assert later[0].generation == (1 if related else 2)
        link = await lineage.read(tx, "lineage", later[0].run_id)
        assert link == (lineage.Parent("root", "a", "r", 1) if related else lineage.Parent(None))
    event = RunCompletion("a", "t", initial[0].run_id, "completed")
    report = await runtime.child_report("a", "root", event)
    assert report.state == (ReportState.READY if related else ReportState.SUPERSEDED)
    assert [body for role, body in await transcript(stores) if role == "user"] == [
        "child",
        "another",
    ]


async def test_later_wake_recovers_unread_child_claim_without_merging_it(stores):
    from actant.runtime.temporal.types import FinalizeRunInput

    model = PausedModel()
    model.release_all()
    ctx = context(stores, model)
    runs = RunActivities(ctx)
    await runs.start_run(StartRunInput("a", "root", "r", 4))
    async with worker(ctx, interleave_inbox=True) as (runtime, _):
        async with stores.thread_transactions([("a", "root"), ("a", "t")]) as group:
            child = group[("a", "t")]
            await runtime.admit_message(
                child, "earlier", parent_thread_id="root", parent=group[("a", "root")], key="first"
            )
            first = await accepted_message(child, "first")
            assert first
        await runs.start_run(StartRunInput("a", "t", "prior", 4, opening=[first[1]]))
        # A direct request is independent of work already claimed. The earlier
        # claim was never used, so it goes back ahead of this request at close.
        async with stores.thread_transaction("a", "t") as tx:
            later = await runtime.admit_message(tx, "later", key="second")
        await runs.finalize_run(FinalizeRunInput("a", "t", "prior", "completed", 0))
        # Deliver only the last wake. Recovery must preserve both groups without
        # a second wake, a polling loop, or a caller retry.
        await runtime.dispatch_message(later)
        handle = runtime.client.get_workflow_handle(later.workflow_id)
        await asyncio.wait_for(handle.result(), 15)
        await Replayer(workflows=[AgentThreadWorkflow]).replay_workflow(
            await handle.fetch_history()
        )
    async with stores.thread_transaction("a", "t") as tx:
        earlier = await accepted_message(tx, "first")
        direct = await accepted_message(tx, "second")
        assert earlier and earlier[0].state == "completed" and earlier[0].generation == 2
        assert direct and direct[0].state == "completed" and direct[0].generation == 3
        assert direct[0].run_id and earlier[0].run_id
        assert await lineage.read(tx, "lineage", earlier[0].run_id) == lineage.Parent(
            "root", "a", "r", 1
        )
        assert await lineage.read(tx, "lineage", direct[0].run_id) == lineage.Parent(None)
    assert [body for role, body in await transcript(stores) if role == "user"] == [
        "earlier",
        "later",
    ]
