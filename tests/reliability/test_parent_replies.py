"""A reply seen by a running turn needs no wake. A stopped parent must remain closed."""

import pytest
from worker_fixtures import context

from actant.runtime import accepted_message, notes, replies, stops
from actant.runtime.temporal.activities.runs import RunActivities
from actant.runtime.temporal.types import (
    FinalizeRunInput,
    RunTurnInput,
    StartRunInput,
    ThreadInput,
)


@pytest.mark.parametrize(
    "case", ["completed", "failed", "exhausted", "cancelled", "stopping", "consumed"]
)
async def test_finalization_wakes_only_unconsumed_replies_after_a_normal_close(stores, case):
    runs = RunActivities(context(stores))
    await runs.start_run(StartRunInput("a", "parent", "run", 3))
    async with stores.thread_transaction("a", "parent") as tx:
        for key in ["first", "second"]:
            note = await notes.post_note(tx, key, key, "report")
            await replies.arm(
                tx, "run", note, ThreadInput("a", "parent"), scope="q", workflow_id="w"
            )
        if case == "stopping":
            await stops.select(
                tx, operation_id="stop", request_id=None, workflow_id="w", scope="q"
            )
    if case == "consumed":
        await runs.run_turn(RunTurnInput("a", "parent", "run", "turn", 1))
    outcome = "completed" if case in ("stopping", "consumed") else case
    close = FinalizeRunInput("a", "parent", "run", outcome, int(case == "consumed"))
    await runs.finalize_run(close)
    await runs.finalize_run(close)
    async with stores.thread_transaction("a", "parent") as tx:
        wake = await accepted_message(tx, "first")
        assert await accepted_message(tx, "second") is None
        if case == "completed":
            assert wake and wake[1].content == "first"
            assert await notes.admitted_note(tx)
            assert [n.key for n in await notes.pending_notes(tx)] == ["second"]
        else:
            assert not wake
            assert not await notes.pending_notes(tx)
            messages = await tx.messages.list_for_thread("a", "parent")
            assert [m.content for m in messages if m.tag == "report"] == ["first", "second"]


async def test_direct_stop_persists_the_reply_without_leaving_a_wake(stores):
    from actant.runtime.cancellation import record_cancelled

    await RunActivities(context(stores)).start_run(StartRunInput("a", "parent", "run", 3))
    async with stores.thread_transaction("a", "parent") as tx:
        note = await notes.post_note(tx, "reply", "result", "report")
        await replies.arm(tx, "run", note, ThreadInput("a", "parent"), scope="q", workflow_id="w")
    assert await record_cancelled(stores, "a", "parent", expected_run_id="run")
    async with stores.thread_transaction("a", "parent") as tx:
        intent = await tx.receipts.get("reply", "run")
        assert intent and intent.state == "settled"
        assert not await accepted_message(tx, "reply")
        saved = await notes.read_note(tx, "reply")
        assert saved and saved.message_id
