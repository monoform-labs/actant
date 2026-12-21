"""An activity replay must return the exact stored batch, including legacy inputs."""

from dataclasses import replace

from actant.runtime import admission
from actant.runtime.interfaces.receipts import Receipt
from actant.runtime.temporal.activities.runs import RunActivities
from actant.runtime.temporal.activities.threads import ThreadActivities
from actant.runtime.temporal.types import (
    ClaimInboxInput,
    InboundMessage,
    StartRunInput,
    ThreadInput,
)
from worker_fixtures import context


async def admit(stores, text):
    async with stores.thread_transaction("a", "t") as tx:
        await admission.accept(
            tx, ThreadInput("a", "t"), InboundMessage(text, key=text), scope="", workflow_id="w"
        )
        saved = await admission.accepted_message(tx, text)
        assert saved
        return saved[1]


async def test_interleaved_retry_cannot_replace_legacy_or_steal_a_later_admission(stores):
    ctx = context(stores)
    await RunActivities(ctx).start_run(StartRunInput("a", "t", "run", 3))
    claim = ThreadActivities(ctx).claim_inbox
    first = await admit(stores, "first")
    older = InboundMessage("legacy", key="carried")
    payload = ClaimInboxInput("a", "t", "run", "id", [older, first])
    assert await claim(payload) == [older, first]
    later = await admit(stores, "later")
    replay = replace(payload, messages=[InboundMessage("wrong"), later])
    assert await claim(replay) == [older, first]
    assert await claim(replace(payload, batch_id="next", messages=[later])) == [later]


async def test_read_batch_stored_before_legacy_snapshots(stores):
    ctx = context(stores)
    await RunActivities(ctx).start_run(StartRunInput("a", "t", "run", 3))
    message = await admit(stores, "message")
    async with stores.thread_transaction("a", "t") as tx:
        await admission.claim(tx, [message], run_id="run", generation=1, execution_id=None)
        await tx.receipts.put(
            Receipt("batch", "old", {"requests": [message.request_id], "run_id": "run"})
        )
    payload = ClaimInboxInput("a", "t", "run", "old", [InboundMessage("legacy"), message])
    assert await ThreadActivities(ctx).claim_inbox(payload) == payload.messages


async def test_start_replay_does_not_imply_the_retry_payload_was_claimed(stores):
    ctx = context(stores)
    runs = RunActivities(ctx)
    first = await admit(stores, "first")
    original = StartRunInput("a", "t", "run", 5, opening=[first])
    selected = await runs.start_run(original)
    assert not selected.conflict and selected.opening is None
    later = await admit(stores, "later")
    ctx.resolve_agent = None
    replay = await runs.start_run(replace(original, opening=[first, later]))
    assert replay.opening == [first]
    assert (
        await runs.start_run(replace(original, opening=[replace(first, content="wrong")]))
    ).opening == [first]
    assert await runs.start_run(original) == selected
    async with stores.thread_transaction("a", "t") as tx:
        untouched = await admission.accepted_message(tx, "later")
        assert untouched and untouched[0].state == "accepted"
    assert await ThreadActivities(ctx).claim_inbox(
        ClaimInboxInput("a", "t", "run", "another", [later])
    ) == [later]
