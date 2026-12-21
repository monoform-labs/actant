"""A late consumer sees both an immutable outcome and any newer work."""

from dataclasses import replace

import pytest

from actant.runtime import admission, stops, thread_snapshot
from actant.runtime.cancellation import record_cancelled
from actant.runtime.temporal.activities.runs import RunActivities
from actant.runtime.temporal.types import (
    FinalizeRunInput,
    InboundMessage,
    StartRunInput,
    ThreadInput,
)
from worker_fixtures import context


async def test_queued_then_withdrawn_message_supersedes_last_run_without_replacing_it(stores):
    runs = RunActivities(context(stores))
    await runs.start_run(StartRunInput("a", "t", "first", 4))
    await runs.finalize_run(FinalizeRunInput("a", "t", "first", "completed", 1))
    async with stores.thread_transaction("a", "t") as tx:
        initial = await thread_snapshot(tx)
        assert initial.completion and initial.completion.succeeded and not initial.busy
        await admission.accept(
            tx, ThreadInput("a", "t"), InboundMessage("second"), scope="q", workflow_id="w"
        )
        pending = await thread_snapshot(tx)
        assert pending.busy and pending.queued and not pending.active
        assert pending.completion == initial.completion
        stop = await stops.select(
            tx, operation_id="cancel", request_id=None, workflow_id="w", scope="q"
        )
        withdrawn = await thread_snapshot(tx)
        assert not withdrawn.busy and withdrawn.cancellation == stop
        assert stop.run_id is None and withdrawn.completion == initial.completion
    await runs.start_run(StartRunInput("a", "t", "next", 4))
    async with stores.thread_transaction("a", "t") as tx:
        following = await thread_snapshot(tx)
        assert following.active and following.run_id == "next" and following.cancellation is None


async def test_cancelled_run_has_no_proof_until_the_cleanup_acknowledgements(stores):
    runs = RunActivities(context(stores))
    await runs.start_run(StartRunInput("a", "t", "run", 4))
    async with stores.thread_transaction("a", "t") as tx:
        target = await stops.select(
            tx, operation_id="stop", request_id=None, workflow_id="w", scope="q"
        )
    assert await record_cancelled(stores, "a", "t", expected_run_id="run")
    async with stores.thread_transaction("a", "t") as tx:
        await stops.acknowledge(tx, "run", cleanup=True)
        assert (await thread_snapshot(tx)).cancellation is None
        await stops.acknowledge(tx, "run", descendants=True)
        observed = await thread_snapshot(tx)
        assert observed.cancellation and observed.cancellation.operation_id == target.operation_id
        assert observed.cancellation.state == stops.CancellationState.CONFIRMED


async def test_replicas_agree_on_revisions_across_close_and_a_withdrawn_successor(stores):
    import asyncio
    from unittest.mock import Mock
    from actant.runtime import AgentRuntime

    a = AgentRuntime(client=Mock(), stores=stores)
    b = AgentRuntime(client=Mock(), stores=stores)
    runs = RunActivities(context(stores))
    await runs.start_run(StartRunInput("a", "t", "run", 2))
    first, duplicate = await asyncio.gather(a.observe_thread("a", "t"), b.observe_thread("a", "t"))
    assert first == duplicate and first[0] > 0
    await runs.finalize_run(FinalizeRunInput("a", "t", "run", "completed", 1))
    closed = await b.observe_thread("a", "t")
    assert closed[0] > first[0] and not closed[1].busy
    async with stores.thread_transaction("a", "t") as tx:
        await a.admit_message(tx, "next")
    staged = await a.observe_thread("a", "t")
    assert staged[0] > closed[0] and staged[1].queued
    stop = await b.cancel_thread("a", "t")
    final = await b.observe_thread("a", "t")
    assert final[0] > staged[0] and final[1].cancellation == stop
    assert await a.observe_thread("a", "t") == final


async def test_projection_position_commits_in_the_same_transaction_as_admission(stores):
    from unittest.mock import Mock
    from actant.runtime import AgentRuntime

    runtime = AgentRuntime(client=Mock(), stores=stores)
    async with stores.thread_transaction("a", "t") as tx:
        before = await runtime.observe_locked(tx)
    assert not before[1].busy
    with pytest.raises(RuntimeError, match="refused"):
        async with stores.thread_transaction("a", "t") as tx:
            await runtime.admit_message(tx, "one", key="op")
            revision, current = await runtime.observe_locked(tx)
            assert revision == before[0] + 1 and current.queued
            raise RuntimeError("refused")
    assert await runtime.observe_thread("a", "t") == before
    assert await runtime.message_receipt("a", "t", key="op") is None
    async with stores.thread_transaction("a", "t") as tx:
        await runtime.admit_message(tx, "one", key="op")
        admitted = await runtime.observe_locked(tx)
        assert admitted[0] == before[0] + 1 and admitted[1].queued
    assert await runtime.observe_thread("a", "t") == admitted
    with pytest.raises(RuntimeError):
        await runtime.observe_locked(tx)


@pytest.mark.parametrize(
    "field", ["position", "scope", "thread_id", "agent_id", "run_id", "owner", "generation"]
)
async def test_snapshot_rejects_crossed_completion(stores, field):
    runs = RunActivities(context(stores))
    await runs.start_run(StartRunInput("a", "t", "run", 2))
    await runs.finalize_run(FinalizeRunInput("a", "t", "run", "completed", 1))
    async with stores.thread_transaction("a", "t") as tx:
        original = await thread_snapshot(tx)
        kind = field if field in ("generation", "owner") else "completion"
        row = await tx.receipts.get(kind, "current" if field == "owner" else "run")
        assert row
        if kind != "completion":
            broken = replace(row, data={**row.data, "number": 2})
        elif field == "position":
            broken = replace(row, position=2)
        elif field == "scope":
            broken = replace(row, scope="another")
        else:
            event = row.data["event"]
            assert isinstance(event, dict)
            broken = replace(row, data={**row.data, "event": {**event, field: "other"}})
        await tx.receipts.put(broken)
        assert (await thread_snapshot(tx)).completion is None
        await tx.receipts.put(row)
        assert await thread_snapshot(tx) == original


@pytest.mark.parametrize("damaged", ["owner", "generation"])
@pytest.mark.parametrize("done", [False, True])
async def test_invalid_owner_is_neither_idle_nor_evidence_for_a_terminal_event(
    stores, damaged, done
):
    from actant.runtime.snapshot import observe

    runs = RunActivities(context(stores))
    await runs.start_run(StartRunInput("a", "t", "run", 4))
    if done:
        await runs.finalize_run(FinalizeRunInput("a", "t", "run", "completed", 1))
    async with stores.thread_transaction("a", "t") as tx:
        before, valid = await observe(tx)
        row = await tx.receipts.get(damaged, "current" if damaged == "owner" else "run")
        assert row
        await tx.receipts.put(replace(row, data={**row.data, "number": True}))
        cursor, uncertain = await observe(tx)
        assert cursor > before and not uncertain.owner_verified
        assert uncertain.busy and uncertain.active is (not done)
        assert uncertain.run_id is uncertain.cancellation is uncertain.completion is None
        assert await observe(tx) == (cursor, uncertain)
        await tx.receipts.put(row)
        later, restored = await observe(tx)
        assert later > cursor and restored == valid and restored.owner_verified
