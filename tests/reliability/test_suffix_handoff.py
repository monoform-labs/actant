"""A late retry cannot undo a new claim on an earlier turn's unread suffix."""

import asyncio
from dataclasses import replace

import pytest
from temporalio.exceptions import ApplicationError
from test_batch_replay import admit
from worker_fixtures import PausedModel, context, transcript, wait

from actant.runtime import admission
from actant.runtime.temporal.activities.runs import RunActivities
from actant.runtime.temporal.activities.threads import ThreadActivities
from actant.runtime.temporal.types import (
    ClaimInboxInput,
    InboundMessage,
    RunTurnInput,
    StartRunInput,
)


@pytest.mark.parametrize("recorded", [True, False])
@pytest.mark.parametrize("pause", ["claimed", "model"])
async def test_returning_an_input_to_the_inbox_is_replay_safe(stores, recorded, pause):
    model = PausedModel()
    model.release[0].set()
    ctx = context(stores, model)
    runs, threads = RunActivities(ctx), ThreadActivities(ctx)
    await runs.start_run(StartRunInput("a", "t", "r", 5))
    first = RunTurnInput("a", "t", "r", "one", 1, [InboundMessage("question")])
    await runs.run_turn(first)
    following = await admit(stores, "following")
    batch = ClaimInboxInput("a", "t", "r", "batch", [following])
    larger = replace(first, new_messages=[*first.new_messages, following], compacted=True)
    if recorded:
        assert await threads.claim_inbox(batch) == [following]
        assert (await runs.run_turn(larger)).unconsumed == 1
    assert await threads.claim_inbox(replace(batch, batch_id="next")) == [following]
    next_turn = RunTurnInput("a", "t", "r", "two", 2, [following])
    task = None
    try:
        if pause == "model":
            task = asyncio.create_task(runs.run_turn(next_turn))
            await wait(model.entered[1])
        if recorded:
            assert (await runs.run_turn(larger)).unconsumed == 1
        elif pause == "model":
            with pytest.raises(ApplicationError):
                await runs.run_turn(larger)
        else:
            # Without a later turn or any prior release this is a legitimate
            # expansion. The next delivery must reclaim the returned suffix.
            assert (await runs.run_turn(larger)).unconsumed == 1
            assert await threads.claim_inbox(replace(batch, batch_id="last")) == [following]
        async with stores.thread_transaction("a", "t") as tx:
            saved = await admission.accepted_message(tx, "following")
            assert saved and saved[0].state == "claimed"
    finally:
        model.release_all()
        if task:
            await task
    assert (await runs.run_turn(next_turn)).stop_reason is None
    assert len(model.calls) == 2
    assert [body for role, body in await transcript(stores) if role == "user"] == [
        "question",
        "following",
    ]


@pytest.mark.parametrize("change", ["different", "unclaimed", "larger"])
async def test_lost_acknowledgement_preserves_the_exact_suffix(stores, change):
    ctx = context(stores)
    runs, threads = RunActivities(ctx), ThreadActivities(ctx)
    await runs.start_run(StartRunInput("a", "t", "r", 5))
    first = RunTurnInput("a", "t", "r", "one", 1, [InboundMessage("question")])
    await runs.run_turn(first)
    following = await admit(stores, "following")
    batch = ClaimInboxInput("a", "t", "r", "batch", [following])
    assert await threads.claim_inbox(batch) == [following]
    larger = replace(first, new_messages=[*first.new_messages, following], compacted=True)
    assert (await runs.run_turn(larger)).unconsumed == 1

    other = await admit(stores, "other")
    if change != "unclaimed":
        assert await threads.claim_inbox(replace(batch, batch_id="another", messages=[other])) == [
            following,
            other,
        ]
    extra = replace(larger, new_messages=[*larger.new_messages, other])
    if change == "larger":
        assert (await runs.run_turn(extra)).unconsumed == 2
    else:
        with pytest.raises(ApplicationError):
            await runs.run_turn(
                replace(larger, new_messages=[*first.new_messages, other])
                if change == "different"
                else extra
            )
    async with stores.thread_transaction("a", "t") as tx:
        old = await admission.accepted_message(tx, "following")
        new = await admission.accepted_message(tx, "other")
        # Returning the extension must leave a reacquired prefix alone.
        assert old and old[0].state == ("accepted" if change == "unclaimed" else "claimed")
        assert new and new[0].state == ("claimed" if change == "different" else "accepted")
