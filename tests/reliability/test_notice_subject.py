"""A retry cannot turn a confirmation notice into another stop or withdrawal."""

from dataclasses import replace
from unittest.mock import AsyncMock

import pytest
from test_batch_replay import admit
from test_stop_proof import first, reserve

from actant.runtime import stops
from actant.runtime.interfaces.receipts import Due


@pytest.mark.parametrize("kind", ["pending", "owner"])
@pytest.mark.parametrize(
    "change",
    ["target", "cleanup", "descendants", "unknown", "reason", "legacy_target", "legacy", "valid"],
)
async def test_notice_must_still_name_its_frozen_proof(stores, kind, change):
    if kind == "pending":
        await admit(stores, "withdrawn")
        await reserve(stores, "first", None)
        await admit(stores, "next")
    else:
        await first(stores)
        async with stores.thread_transaction("a", "t") as tx:
            await stops.acknowledge(tx, "old", cleanup=True, descendants=True)

    async with stores.thread_transaction("a", "t") as tx:
        original = await stops.lookup(tx, "first")
        assert original and original.state == stops.CancellationState.CONFIRMED
        notice = await tx.receipts.get("stop_notice", "first")
        row = await tx.receipts.get("stop", "first")
        assert notice and row
        updates = {
            "target": {"targeted_requests": ["new"]},
            "legacy_target": {"run_id": "foreign"}
            if kind == "owner"
            else {"targeted_requests": ["new"]},
            "cleanup": {"cleanup_complete": False},
            "descendants": {"descendants_complete": False},
            "unknown": {"unresolved_calls": ["new"]},
            "reason": {"reason": "other"},
        }
        await tx.receipts.put(replace(row, data={**row.data, **updates.get(change, {})}))
        if change.startswith("legacy"):
            await tx.receipts.put(replace(notice, data={}, position=0))
    handler = AsyncMock()
    valid = change in {"valid", "legacy"}
    delivered = await stops.notify(
        stores, Due("a", "t", "first"), handler, scope="", due_by=float("inf"), lease=30
    )
    assert delivered == valid
    if valid:
        handler.assert_awaited_once_with(original)
    else:
        handler.assert_not_awaited()
        async with stores.thread_transaction("a", "t") as tx:
            pending = await tx.receipts.get("stop_notice", "first")
            assert pending and pending.state == "pending"
