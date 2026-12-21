"""A restored batch must describe one unambiguous list of inputs."""

from dataclasses import replace

import pytest
from test_batch_replay import admit
from worker_fixtures import context

from actant.runtime.temporal.activities.runs import RunActivities
from actant.runtime.temporal.activities.threads import ThreadActivities
from actant.runtime.temporal.types import ClaimInboxInput, InboundMessage, StartRunInput


@pytest.mark.parametrize("damage", ["duplicate", True, "1", 1.0])
async def test_ambiguous_batch_cannot_replay_an_input_twice_or_move_a_legacy_message(
    stores, damage
):
    ctx = context(stores)
    await RunActivities(ctx).start_run(StartRunInput("a", "t", "run", 3))
    claim = ThreadActivities(ctx).claim_inbox
    first = await admit(stores, "first")
    payload = ClaimInboxInput("a", "t", "run", "id", [first, InboundMessage("legacy")])
    actual = await claim(payload)
    assert actual and len(actual) == 2
    async with stores.thread_transaction("a", "t") as tx:
        row = await tx.receipts.get("batch", "id")
        assert row
        legacy = row.data["legacy"]
        assert isinstance(legacy, list) and len(legacy) == 1
        _, message = legacy[0]
        patch = (
            {"requests": [first.request_id] * 2}
            if damage == "duplicate"
            else {"legacy": [[damage, message]]}
        )
        await tx.receipts.put(replace(row, data={**row.data, **patch}))
    with pytest.raises(ValueError):
        await claim(payload)
    async with stores.thread_transaction("a", "t") as tx:
        await tx.receipts.put(row)
    assert await claim(payload) == actual
