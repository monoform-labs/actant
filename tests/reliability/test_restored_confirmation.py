"""A stop and its matching notice must use the stored protocol types."""

from dataclasses import replace
from unittest.mock import AsyncMock

import pytest
from test_stop_proof import first

from actant.runtime import stops
from actant.runtime.interfaces.receipts import Due


@pytest.mark.parametrize("as_string", [True, False])
@pytest.mark.parametrize("target", ["stop", "stop_notice"])
@pytest.mark.parametrize(
    "field", ["generation", "active", "acknowledged", "cleanup_complete", "descendants_complete"]
)
async def test_restored_status_cannot_coerce_a_string_or_number_into_proof(
    stores, target, field, as_string
):
    await first(stores)
    async with stores.thread_transaction("a", "t") as tx:
        await stops.acknowledge(tx, "old", cleanup=True, descendants=True)
        row = await tx.receipts.get(target, "first")
        assert row
        fields = row.data if target == "stop" else row.data["event"]
        assert isinstance(fields, dict)
        changed = {**fields, field: True if field == "generation" else int(bool(fields[field]))}
        if as_string:
            changed[field] = str(fields[field])
        data = changed if target == "stop" else {**row.data, "event": changed}
        await tx.receipts.put(replace(row, data=data))
        with pytest.raises(ValueError):
            await stops.lookup(tx, "first")
    handler = AsyncMock()
    with pytest.raises(ValueError):
        await stops.notify(
            stores, Due("a", "t", "first"), handler, scope="", due_by=float("inf"), lease=30
        )
    handler.assert_not_awaited()
    async with stores.thread_transaction("a", "t") as tx:
        await tx.receipts.put(row)
        found = await stops.lookup(tx, "first")
        assert found and found.state == stops.CancellationState.CONFIRMED


@pytest.mark.parametrize("successor", [False, True])
@pytest.mark.parametrize("damaged", ["owner", "generation"])
async def test_repair_reopens_proof_of_this_run_only(stores, damaged, successor):
    from actant.runtime.temporal.types import StartRunInput

    runs = await first(stores)
    if successor:
        await runs.start_run(StartRunInput("a", "t", "next", 3))
    async with stores.thread_transaction("a", "t") as tx:
        row = await tx.receipts.get(damaged, "current" if damaged == "owner" else "old")
        assert row
        await tx.receipts.put(replace(row, data={**row.data, "number": str(row.position)}))
        await stops.acknowledge(tx, "old", cleanup=True, descendants=True)
        stop = await stops.lookup(tx, "first")
        assert stop and not stop.terminal
        assert not await tx.receipts.ordered("stop_notice")
        await tx.receipts.put(row)
        await stops.acknowledge(tx, "old", cleanup=True, descendants=True)
        stop = await stops.lookup(tx, "first")
        assert stop and stop.state == stops.CancellationState.CONFIRMED
        assert (await tx.threads.get("a", "t")).active_run_id == ("next" if successor else None)
