"""Control fields in a restored request cannot be coerced into another position."""

from dataclasses import replace

import pytest
from worker_fixtures import context

from actant.runtime import admission, stops
from actant.runtime.temporal.activities.runs import RunActivities
from actant.runtime.temporal.types import StartRunInput
from test_batch_replay import admit


@pytest.mark.parametrize(
    ("part", "field"),
    [
        ("receipt", "generation"),
        ("receipt", "position"),
        ("message", "position"),
        (None, "claim_order"),
    ],
)
@pytest.mark.parametrize("wrong", [True, 1.0, "1"])
async def test_wrong_json_type_cannot_select_the_first_request(stores, part, field, wrong):
    offered = await admit(stores, "one")
    await RunActivities(context(stores)).start_run(
        StartRunInput("a", "t", "run", 3, opening=[offered])
    )
    async with stores.thread_transaction("a", "t") as tx:
        row = await tx.receipts.get("inbox", offered.request_id)
        assert row
        data = dict(row.data)
        if part:
            fields = data[part]
            assert isinstance(fields, dict)
            data[part] = {**fields, field: wrong}
        else:
            data[field] = wrong
        await tx.receipts.put(replace(row, data=data))
        with pytest.raises(ValueError):
            await stops.select(tx, operation_id="stop", request_id=None, workflow_id="w", scope="")
        assert not await tx.receipts.get("closing", "run")
        assert not await tx.receipts.get("stop", "stop")
        await tx.receipts.put(row)
        assert await admission.lookup(tx, row.key)
