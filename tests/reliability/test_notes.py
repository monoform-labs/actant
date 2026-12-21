"""A new note can supply context to the next turn. Only a separate admission authorizes work."""

import asyncio

import pytest

from actant.runtime import pending_notes, post_note, read_note, record_notes, admitted_note
from actant.llm.providers.fake import FakeLLM, FakeResponse
from actant.runtime.temporal.activities.runs import RunActivities
from actant.runtime.temporal.types import (
    CompactionConfig,
    InboundMessage,
    RunTurnInput,
    StartRunInput,
)
from worker_fixtures import context, worker


async def test_ordered_notes_cannot_wake_anyone_or_replace_the_original(stores):
    async with stores.thread_transaction("a", "t") as tx:
        first = await post_note(tx, "z", "original", "report1")
        assert await post_note(tx, "z", "late", "conflicting") == first
        second = await post_note(tx, "a", "another", "report2")
        assert await pending_notes(tx) == [first, second]
    assert await stores.messages.list_for_thread("a", "t") == []
    assert await stores.due_receipts("inbox", "", before=1e11, limit=10) == []
    with pytest.raises(asyncio.CancelledError):
        async with stores.thread_transaction("a", "t") as tx:
            await record_notes(tx)
            raise asyncio.CancelledError
    async with stores.thread_transaction("a", "t") as tx:
        assert await pending_notes(tx) == [first, second]
        await record_notes(tx)
        await record_notes(tx)
        assert not await pending_notes(tx)
        saved = await read_note(tx, "z")
        assert saved and saved.message_id and not saved.request_id
        assert await post_note(tx, "z", "late", "other") == saved
    rows = await stores.messages.list_for_thread("a", "t")
    assert [(r.content, r.tag) for r in rows] == [("original", "report1"), ("another", "report2")]
    assert rows[0].id == saved.message_id


@pytest.mark.parametrize("measuring", [True, False])
@pytest.mark.parametrize("inbound", [True, False])
async def test_turn_reads_notes_after_its_opening_once_and_retry_cannot_consume_later_notes(
    stores, inbound, measuring
):
    model = FakeLLM([FakeResponse(text="done")], context_window_tokens=10000)
    activities = RunActivities(context(stores, model))
    await activities.start_run(StartRunInput("a", "t", "owner", 5))
    async with stores.thread_transaction("a", "t") as tx:
        await post_note(tx, "1", "first", "tag1")
        with pytest.raises(ValueError, match="during a run"):
            await record_notes(tx)
    payload = RunTurnInput(
        "a",
        "t",
        "owner",
        "turn",
        1,
        new_messages=[InboundMessage(content="opening")] if inbound else [],
        context_compaction=CompactionConfig(threshold=0.8) if measuring else None,
    )
    decision = await activities.run_turn(payload)
    async with stores.thread_transaction("a", "t") as tx:
        late = await post_note(tx, "2", "late", "tag2")
    assert await activities.run_turn(payload) == decision
    [(_, messages, _)] = model.calls
    expected = ["opening", "first"] if inbound else ["first"]
    assert [m.content for m in messages if m.role == "user"] == expected
    rows = await stores.messages.list_for_thread("a", "t")
    assert [m.content for m in rows] == [*expected, "done"]
    async with stores.thread_transaction("a", "t") as tx:
        assert await pending_notes(tx) == [late]


@pytest.mark.parametrize("cancel", [True, False])
async def test_one_admission_carries_all_notes_even_when_its_wake_is_cancelled(stores, cancel):
    model = FakeLLM([FakeResponse(text="done")])
    async with worker(context(stores, model)) as (runtime, _):
        async with stores.thread_transaction("a", "t") as tx:
            await post_note(tx, "one", "first", "report1")
            await post_note(tx, "two", "next", "report2")
            with pytest.raises(ValueError, match="first pending"):
                await runtime.admit_message(
                    tx, "next", key="two", tag="report2", activate_note=True
                )
            receipt = await runtime.admit_message(
                tx, "first", key="one", tag="report1", activate_note=True
            )
            saved = await admitted_note(tx)
            assert saved and saved.request_id == receipt.request_id
            with pytest.raises(ValueError, match="outstanding wake"):
                await runtime.admit_message(
                    tx, "next", key="two", tag="report2", activate_note=True
                )
            with pytest.raises(ValueError, match="overtake"):
                await record_notes(tx)
        if cancel:
            await runtime.cancel_thread("a", "t", request_id=receipt.request_id)
            assert (await runtime.dispatch_message(receipt)).state == "cancelled"
        else:
            await runtime.dispatch_message(receipt)
            await asyncio.wait_for(
                runtime.client.get_workflow_handle(receipt.workflow_id).result(), 10
            )
        async with stores.thread_transaction("a", "t") as tx:
            assert await admitted_note(tx) is None and await pending_notes(tx) == []
        rows = await stores.messages.list_for_thread("a", "t")
        assert [r.content for r in rows if r.role == "user"] == ["first", "next"]
        assert len(model.calls) == int(not cancel)
