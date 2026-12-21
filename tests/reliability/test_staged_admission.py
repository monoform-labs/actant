"""A handled rejection cannot leave runnable work in the caller's transaction."""

from unittest.mock import Mock

import pytest

from actant.runtime import AgentRuntime, admission, lineage, notes


@pytest.mark.parametrize("note", [True, False])
async def test_rejection_before_attachment_cannot_commit_a_receipt(stores, note):
    runtime = AgentRuntime(client=Mock(), stores=stores)
    key = ("a", "child")
    async with stores.thread_transaction(*key) as tx:
        if note:
            await notes.post_note(tx, "question", "hello", "reply")
        with pytest.raises(lineage.LineageConflict, match="missing parent"):
            await runtime.admit_message(
                tx,
                "hello",
                key="question",
                tag="reply",
                activate_note=note,
                parent_thread_id="missing",
                parent_run_id="no-owner",
            )
    async with stores.thread_transaction(*key) as tx:
        assert await admission.accepted_message(tx, "question") is None
        assert await notes.admitted_note(tx) is None
        assert len(await notes.pending_notes(tx)) == int(note)
        assert not await tx.receipts.ordered("parent")
        assert not await tx.receipts.get("sequence", "inbox")
        fresh = await runtime.admit_message(
            tx, "hello", key="question", tag="reply", activate_note=note
        )
        assert fresh.position == 1


async def test_rejected_reparent_keeps_the_first_opening_and_thread(stores):
    runtime = AgentRuntime(client=Mock(), stores=stores)
    async with stores.thread_transaction("a", "child") as tx:
        original = await runtime.admit_message(tx, "alone")
        with pytest.raises(lineage.LineageConflict, match="queued work"):
            await runtime.admit_message(tx, "under parent", parent_thread_id="external")
    async with stores.thread_transaction("a", "child") as tx:
        row = await tx.threads.get("a", "child")
        assert row.parent_thread_id is None
        assert [r.key for r in await tx.receipts.ordered("inbox")] == [original.request_id]
        assert (await runtime.admit_message(tx, "still alone")).position == 2
