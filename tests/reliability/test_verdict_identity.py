"""A scoped verdict must never repair a different effect or a corrupted attempt."""

from dataclasses import replace

import pytest
from test_verdict_input import uncertain

from actant.runtime import reconcile_tool_effect, tool_effect


@pytest.mark.parametrize(
    "change",
    [
        "call_id",
        "run_id",
        "turn_id",
        "token",
        "attempt",
        "position",
        "state",
        "applied",
        "evidence",
        "operation_id",
        "expected",
        "retry_safe",
        "decision_id",
        "other_thread",
        "legacy",
        "control",
    ],
)
async def test_verdict_requires_exact_operation_and_consistent_receipt(stores, change):
    operation = await uncertain(stores)
    thread = "other" if change == "other_thread" else "t"
    async with stores.thread_transaction("a", "t") as tx:
        row = await tx.receipts.get("effect", "call")
        assert row
    data = dict(row.data)
    if change == "operation_id":
        operation = "op_" + "0" * 64
    overrides = {
        "call_id": "wrong",
        "run_id": "other",
        "turn_id": "other",
        "token": "",
        "attempt": True,
        "applied": False,
        "evidence": "premature",
        "operation_id": operation,
        "expected": "completed",
        "retry_safe": "false",
        "decision_id": "other",
    }
    if change in overrides:
        data[change] = overrides[change]
    if change == "legacy":
        data.pop("turn_id", None)
    if change == "position":
        row = replace(row, position=2)
    if change == "state":
        row = replace(row, state="completed")
    original = replace(row, data=data)
    async with stores.thread_transaction("a", thread) as tx:
        await tx.receipts.put(original)
    response = reconcile_tool_effect(
        stores, "a", thread, "call", operation_id=operation, applied=True, evidence="journal/3"
    )
    if change in ("legacy", "control"):
        result = await response
        assert result.state == "reconciled" and result.applied
        assert await tool_effect(stores, "a", "t", "call") == result
    else:
        with pytest.raises(ValueError):
            await response
        async with stores.thread_transaction("a", thread) as tx:
            assert await tx.receipts.get("effect", "call") == original
            assert not await tx.receipts.get("effect", "wrong")


@pytest.mark.parametrize("legacy", [True, False])
@pytest.mark.parametrize("missing", [True, False])
async def test_reconcile_after_retention_only_with_an_independent_turn(
    stores, monkeypatch, legacy, missing
):
    operation = await uncertain(stores)
    if legacy:
        async with stores.thread_transaction("a", "t") as tx:
            row = await tx.receipts.get("effect", "call")
            assert row
            await tx.receipts.put(
                replace(row, data={k: v for k, v in row.data.items() if k != "turn_id"})
            )
    get = type(stores.tool_calls).get

    async def pruned(self, call_id):
        if missing:
            raise KeyError(call_id)
        return replace(await get(self, call_id), turn_id="not-the-same-turn")

    monkeypatch.setattr(type(stores.tool_calls), "get", pruned)
    result = reconcile_tool_effect(
        stores, "a", "t", "call", operation_id=operation, applied=False, evidence="journal/4"
    )
    if missing and not legacy:
        assert (await result).state == "reconciled"
    else:
        with pytest.raises(ValueError):
            await result
