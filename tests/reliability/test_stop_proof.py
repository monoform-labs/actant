"""A proof for an old run can complete its receipt, never a successor's."""

from dataclasses import replace

import pytest
from worker_fixtures import context

from actant.runtime import admission, resources, stops, thread_snapshot
from actant.runtime.cancellation import record_cancelled
from actant.runtime.interfaces.receipts import Due
from actant.runtime.temporal.activities.runs import RunActivities
from actant.runtime.temporal.types import StartRunInput
from test_batch_replay import admit


async def reserve(stores, operation, run):
    async with stores.thread_transaction("a", "t") as tx:
        target = await stops.select(
            tx, operation_id=operation, request_id=None, scope="", workflow_id="w"
        )
        assert target.run_id == run
        return target


async def first(stores):
    runs = RunActivities(context(stores))
    await runs.start_run(StartRunInput("a", "t", "old", 3))
    await reserve(stores, "first", "old")
    await reserve(stores, "second", "old")
    assert await record_cancelled(stores, "a", "t", expected_run_id="old")
    assert await resources.retire(stores, None, Due("a", "t", "old"))
    return runs


@pytest.mark.parametrize("order", ["descendants", "cleanup"])
@pytest.mark.parametrize("successor", ["active", "withdrawn", "cancelled", "absent"])
async def test_acknowledge_exact_old_run_after_an_ordinary_handoff(stores, order, successor):
    runs = await first(stores)
    async with stores.thread_transaction("a", "t") as tx:
        await stops.acknowledge(tx, "old", **{order: True})
    if successor == "withdrawn":
        await admit(stores, "later")
        await reserve(stores, "last", None)
    elif successor != "absent":
        await runs.start_run(StartRunInput("a", "t", "new", 3))
        if successor == "cancelled":
            await reserve(stores, "last", "new")
            await record_cancelled(stores, "a", "t", expected_run_id="new")
    async with stores.thread_transaction("a", "t") as tx:
        before = await thread_snapshot(tx)
        prior = await stops.lookup(tx, "last")
        await stops.acknowledge(
            tx, "old", **{"cleanup" if order == "descendants" else "descendants": True}
        )
        for key in ("first", "second"):
            stop = await stops.lookup(tx, key)
            assert stop and stop.state == stops.CancellationState.CONFIRMED
            assert stop.descendants_complete and stop.cleanup_complete
            assert await tx.receipts.get("stop_notice", key)
        after = await thread_snapshot(tx)
        if successor != "absent":
            assert before == after
            assert await stops.lookup(tx, "last") == prior
        else:
            assert after.cancellation and after.cancellation.run_id == "old"
        await stops.acknowledge(tx, "old", cleanup=False, descendants=False)
        assert await thread_snapshot(tx) == after
        assert not await tx.receipts.ordered("inbox", state=admission.SubmissionState.ACCEPTED)


@pytest.mark.parametrize(
    "changed", ["agent_id", "thread_id", "run_id", "position", "scope", "generation"]
)
async def test_proof_for_different_work_cannot_confirm_a_stop(stores, changed):
    await first(stores)
    async with stores.thread_transaction("a", "t") as tx:
        kind = "generation" if changed == "generation" else "completion"
        row = await tx.receipts.get(kind, "old")
        assert row
        if changed == "generation":
            broken = replace(row, data={**row.data, "number": 8})
        elif changed == "position":
            broken = replace(row, position=38)
        elif changed == "scope":
            broken = replace(row, scope="other")
        else:
            event = row.data["event"]
            assert isinstance(event, dict)
            broken = replace(row, data={**row.data, "event": {**event, changed: "other"}})
        await tx.receipts.put(broken)
        await stops.acknowledge(tx, "old", cleanup=True, descendants=True)
        assert not await tx.receipts.ordered("stop_notice")
        assert not (await thread_snapshot(tx)).cancellation
        for key in ("first", "second"):
            stop = await stops.lookup(tx, key)
            assert stop and not stop.terminal
        await tx.receipts.put(row)
        await stops.acknowledge(tx, "old", cleanup=True, descendants=True)
        assert len(await tx.receipts.ordered("stop_notice")) == 2
