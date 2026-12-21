"""A published timeout has to represent an actual positive duration."""

from dataclasses import replace

import pytest

from actant.runtime import ActivityTimeouts
from actant.runtime.interfaces.receipts import Receipt
from actant.runtime.notifications import claim_delivery


@pytest.mark.parametrize(
    "field", ["turn_s", "compact_s", "tool_s", "turn_heartbeat_s", "tool_heartbeat_s"]
)
@pytest.mark.parametrize("value", [float("inf"), float("nan"), 1e-10, 1e100, True])
def test_reject_unusable_activity_duration_before_start(field, value):
    with pytest.raises(ValueError):
        replace(ActivityTimeouts(), **{field: value})


@pytest.mark.parametrize("value", [float("inf"), float("nan"), 0, -1, 1e-10, True])
async def test_delivery_cannot_reserve_an_invisible_or_already_expired_lease(stores, value):
    row = Receipt("completion", "r", {}, state="pending", ready_at=0)
    async with stores.thread_transaction("a", "t") as tx:
        await tx.receipts.put(row)
        with pytest.raises(ValueError):
            await claim_delivery(tx, row, lease_seconds=value)
        assert await tx.receipts.get("completion", "r") == row
