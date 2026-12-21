"""The stop selection must take effect before its first Temporal RPC."""

import asyncio
from dataclasses import replace

import pytest
from temporalio import activity
from temporalio.client import WorkflowExecutionStatus
from temporalio.worker import Replayer

from actant.runtime import admission, stops
from actant.runtime.temporal.activities.runs import RunActivities
from actant.runtime.temporal.activities.threads import ThreadActivities
from actant.runtime.temporal.types import (
    ClaimInboxInput,
    InboundMessage,
    RunTurnInput,
    StartRunInput,
    TurnResult,
)
from actant.runtime.temporal.workflow import AgentThreadWorkflow
from test_batch_replay import admit
from worker_fixtures import PausedModel, context, transcript, wait, worker


async def test_prior_claim_replays_but_subsequent_signals_are_deferred(stores):
    ctx = context(stores)
    await RunActivities(ctx).start_run(StartRunInput("a", "t", "run", 3))
    claim = ThreadActivities(ctx).claim_inbox
    first = await admit(stores, "first")
    batch = ClaimInboxInput("a", "t", "run", "before", [first])
    assert await claim(batch) == [first]
    queued = await admit(stores, "queued")
    async with stores.thread_transaction("a", "t") as tx:
        target = await stops.select(
            tx, operation_id="stop", request_id=first.request_id, workflow_id="w", scope=""
        )
        assert target.targeted_requests == (first.request_id,)
    later = await admit(stores, "later")
    assert await claim(batch) == [first]
    mixed = [InboundMessage("legacy"), queued, later]
    assert await claim(replace(batch, batch_id="after", messages=mixed)) is None
    async with stores.thread_transaction("a", "t") as tx:
        assert not await tx.receipts.get("batch", "after")
        for key in ("queued", "later"):
            row = await admission.accepted_message(tx, key)
            assert row and row[0].state == "accepted"


@pytest.mark.parametrize("durable", [False, True])
async def test_interleave_during_delayed_stop_delivery_preserves_successor(stores, durable):
    model = PausedModel()
    ctx = context(stores, model)
    runs = RunActivities(ctx)

    @activity.defn(name="run_turn")
    async def run_turn(payload: RunTurnInput) -> TurnResult:
        result = await runs.run_turn(payload)
        return replace(result, reminded=True) if payload.turn_index == 1 else result

    async with worker(ctx, replace=[run_turn], interleave_inbox=True) as (runtime, send):
        first = await send("first")
        try:
            await wait(model.entered[0])
            async with stores.thread_transaction("a", "t") as tx:
                target = await stops.select(
                    tx,
                    operation_id="reserved",
                    request_id=None,
                    workflow_id=first.id,
                    scope=runtime._scope,
                )
            assert len(target.targeted_requests) == 1
            await first.signal(AgentThreadWorkflow.inbound, InboundMessage("old sender"))
            if durable:
                await runtime.send_message("a", "t", "next", key="successor")
            model.release_all()
            assert await asyncio.wait_for(first.result(), 15) == "stopped"
            assert (await first.describe()).status == WorkflowExecutionStatus.CONTINUED_AS_NEW
            await Replayer(workflows=[AgentThreadWorkflow]).replay_workflow(
                await first.fetch_history()
            )
        finally:
            model.release_all()
    async with stores.thread_transaction("a", "t") as tx:
        later = await admission.accepted_message(tx, "successor")
        if durable:
            assert later and later[0].state == "completed"
            assert later[0].generation == 2 and later[0].execution_id != first.run_id
        owner = await tx.receipts.get("owner", "current")
        assert owner and owner.position == 2
    assert [body for role, body in await transcript(stores) if role == "user"] == [
        "first",
        "old sender",
    ] + (["next"] if durable else [])


@pytest.mark.parametrize("retry", [True, False])
@pytest.mark.parametrize("outcome", ["cancelled", "completed"])
async def test_unseen_target_cannot_reappear_as_a_new_submission(stores, retry, outcome):
    from actant.runtime.temporal.types import FinalizeRunInput

    ctx = context(stores)
    runs = RunActivities(ctx)
    await runs.start_run(StartRunInput("a", "t", "run", 4))
    original = RunTurnInput("a", "t", "run", "turn", 1, [InboundMessage("question")])
    await runs.run_turn(original)
    offered = await admit(stores, "suffix")
    assert await ThreadActivities(ctx).claim_inbox(
        ClaimInboxInput("a", "t", "run", "retry", [offered])
    ) == [offered]
    async with stores.thread_transaction("a", "t") as tx:
        target = await stops.select(
            tx, operation_id="stop", request_id=offered.request_id, workflow_id="w", scope=""
        )
        assert target.targeted_requests == (offered.request_id,)
    if retry:
        expanded = replace(
            original, compacted=True, new_messages=[*original.new_messages, offered]
        )
        assert (await runs.run_turn(expanded)).unconsumed == 1
    await runs.finalize_run(FinalizeRunInput("a", "t", "run", outcome, 1))
    async with stores.thread_transaction("a", "t") as tx:
        suffix = await admission.accepted_message(tx, "suffix")
        assert suffix and suffix[0].state == "cancelled" and suffix[0].run_id == "run"
        assert not await admission.available(tx, [offered])
    assert not await stores.due_receipts("inbox", "", before=1e12, limit=10)
