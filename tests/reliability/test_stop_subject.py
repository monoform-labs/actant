"""Never turn an inconsistent restore or an invalid key into a cancellation."""

from dataclasses import replace
from typing import Any

import pytest
from worker_fixtures import context

from actant.runtime import admission, stops
from actant.runtime.temporal.activities.runs import RunActivities
from actant.runtime.temporal.types import StartRunInput
from test_batch_replay import admit


async def select(tx, request_id=None, *, key="stop"):
    return await stops.select(
        tx, operation_id=key, request_id=request_id, workflow_id="w", scope=""
    )


@pytest.mark.parametrize("key", [0, 42, b"invalid", "a\0b", "🚀" * 65])
async def test_invalid_operation_cannot_withdraw_a_valid_input(stores, key: Any):
    request = await admit(stores, "one")
    async with stores.thread_transaction("a", "t") as tx:
        with pytest.raises(ValueError, match="operation ID"):
            await select(tx, key=key)
        assert await admission.available(tx, [request]) == [request]
        assert not await tx.receipts.ordered("stop")
        assert (await select(tx, key="🚀" * 64)).terminal


@pytest.mark.parametrize(
    "field",
    [
        "agent_id",
        "thread_id",
        "request_id",
        "generation",
        "execution_id",
        "position",
        "state",
        "scope",
    ],
)
@pytest.mark.parametrize("specific", [True, False])
async def test_conflicting_claim_cannot_expand_a_stop(stores, field, specific):
    offered = await admit(stores, "one")
    await RunActivities(context(stores)).start_run(
        StartRunInput("a", "t", "run", 3, opening=[offered])
    )
    async with stores.thread_transaction("a", "t") as tx:
        row = await tx.receipts.get("inbox", offered.request_id)
        assert row
        if field == "scope":
            damaged = replace(row, scope="other")
        else:
            original = row.data["receipt"]
            assert isinstance(original, dict)
            value = {"state": "accepted", "generation": 2, "position": 42}.get(field, "other")
            damaged = replace(row, data={**row.data, "receipt": {**original, field: value}})
        await tx.receipts.put(damaged)
        with pytest.raises(ValueError):
            await select(tx, offered.request_id if specific else None)
        assert not await tx.receipts.get("closing", "run")
        assert not await tx.receipts.get("stop", "stop")
        assert await tx.receipts.get("inbox", row.key) == damaged
        await tx.receipts.put(row)
        assert (await select(tx, offered.request_id if specific else None)).targeted_requests == (
            row.key,
        )


@pytest.mark.parametrize(
    "field", ["agent_id", "thread_id", "operation_id", "scope", "generation", "state"]
)
async def test_stop_lease_validates_the_record_under_its_own_lock(stores, field):
    await RunActivities(context(stores)).start_run(StartRunInput("a", "t", "run", 3))
    async with stores.thread_transaction("a", "t") as tx:
        await select(tx)
        row = await tx.receipts.get("stop", "stop")
        assert row
        value = {"state": "confirmed", "generation": 9}.get(field, "other")
        damaged = replace(row, data={**row.data, field: value})
        await tx.receipts.put(damaged)
        with pytest.raises(ValueError):
            await stops.claim(tx, "stop", scope="")
        assert await tx.receipts.get("stop", "stop") == damaged
