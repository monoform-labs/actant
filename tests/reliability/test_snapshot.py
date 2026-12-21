"""A late consumer sees both an immutable outcome and any newer work."""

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
