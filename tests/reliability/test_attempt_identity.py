"""A handover must not create an unreadable claim or silently change the operation."""

from dataclasses import replace

import pytest
from test_effect_claims import claim, create

from actant.runtime import effects
from actant.tools.calls import ToolCallStatus


@pytest.mark.parametrize(
    ("status", "invalid"),
    [
        ("running", {"attempt": 0}),
        ("running", {"attempt": -1}),
        ("running", {"attempt": 2**63}),
        ("running", {"attempt": True}),
        ("running", {"attempt": "1"}),
        ("running", {"attempt": 1.0}),
        ("running", {"retry_safe": "false"}),
        ("running", {"retry_safe": 1}),
        ("requested", {}),
        ("completed", {}),
        ("failed", {}),
        ("running", {"decision_id": "unexpected"}),
        ("waiting", {"retry_safe": True}),
        ("waiting", {"decision_id": False}),
        ("waiting", {"decision_id": ""}),
        ("waiting", {"decision_id": "x\0y"}),
    ],
)
async def test_reject_malformed_attempt_before_updating_the_store(stores, status, invalid):
    record = await create(stores, ToolCallStatus(status))
    args = {"expected": record.status, "attempt": 1, "retry_safe": False, "interrupted": "unknown"}
    with pytest.raises(ValueError, match="attempt"):
        await effects.claim(stores, record, **(args | invalid))
    async with stores.thread_transaction("a", "t") as tx:
        assert await tx.receipts.get("effect", record.id) is None
        assert await tx.tool_calls.get(record.id) == record


@pytest.mark.parametrize("stage", ["preparing", "invoking"])
@pytest.mark.parametrize("legacy", [True, False])
async def test_same_name_from_another_turn_cannot_take_over_an_attempt(stores, stage, legacy):
    record = await create(stores)
    owned = await claim(stores, record, safe=True)
    assert owned
    if stage == "invoking":
        assert await effects.begin(stores, record, owned)
    async with stores.thread_transaction("a", "t") as tx:
        row = await tx.receipts.get("effect", record.id)
        assert row
        other = replace(record, turn_id="other")
        data = {**row.data, "operation_id": effects.operation_id(other), "turn_id": other.turn_id}
        if legacy:
            del data["turn_id"]
        previous = replace(row, data=data)
        await tx.receipts.put(previous)
    assert await claim(stores, record, 2, safe=True) is None
    async with stores.thread_transaction("a", "t") as tx:
        assert await tx.receipts.get("effect", record.id) == previous
        assert await tx.tool_calls.get(record.id) == record
        current = await effects.lookup(tx, record.id)
    if stage == "preparing":
        assert current and await effects.begin(stores, record, current) is None
