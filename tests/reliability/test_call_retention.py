"""Pruning a call projection cannot unreserve it in remaining evidence."""

from dataclasses import replace

import pytest
from test_workflow_thread import _tool_call

from actant.llm.messages import Message
from actant.runtime.effects import interrupt
from actant.runtime.interfaces.receipts import Receipt
from actant.runtime.temporal.activities import call_ids
from actant.runtime.temporal.types import RunTurnInput
from actant.tools.calls import ToolCallRecord, ToolCallStatus


def assistant(key="id"):
    return Message(role="assistant", tool_calls=[replace(_tool_call("echo"), id=key)])


@pytest.mark.parametrize(
    "source", ["effect", "alias", "pending", "foreign", "missing", "admission"]
)
async def test_remaining_evidence_blocks_unsettled_provider_address(stores, source):
    key = "prior" if source in ("alias", "pending", "foreign", "missing") else "id"
    prior = ToolCallRecord(
        key, "group", "run", "a", "t", "old", 1, "echo", {}, ToolCallStatus.RUNNING
    )
    payload = RunTurnInput("a", "t", "r", "turn", 2)
    async with stores.thread_transaction("a", "t") as tx:
        if key != "id":
            await tx.receipts.put(Receipt("provider_call", "id", {"id": key, "turn_id": "old"}))
        if source in ("alias", "effect"):
            assert await interrupt(tx, prior)
        if source == "pending":
            await tx.tool_calls.save(prior)
        if source == "admission":
            await tx.receipts.put(Receipt("tool_admission", "id", {"turn_id": "old"}))
    if source == "foreign":
        await stores.tool_calls.save(
            replace(prior, thread_id="another", status=ToolCallStatus.COMPLETED)
        )
    with pytest.raises(ValueError):
        async with stores.thread_transaction("a", "t") as tx:
            await call_ids.allocate_calls(tx, payload, assistant())
    with pytest.raises(KeyError):
        await stores.tool_calls.get("id")


@pytest.mark.parametrize("history", ["call", "pair", "result"])
async def test_retained_transcript_ids_are_never_reallocated(stores, history, monkeypatch):
    payload = RunTurnInput("a", "t", "r", "turn", 2)
    async with stores.thread_transaction("a", "t") as tx:
        if history != "result":
            await tx.messages.append_assistant("a", "t", "old", assistant())
        if history != "call":
            await tx.messages.append_tool_result("a", "t", "old", "id", "echo", {"result": "old"})
        await tx.messages.append_assistant("a", "t", "other", assistant("fresh"))
        # Try a collision on the generated replacement too.
        names = iter(["new-group", "fresh", "unused"])
        monkeypatch.setattr(call_ids, "new_id", lambda prefix: next(names))
        updated, [new] = await call_ids.allocate_calls(tx, payload, assistant())
        assert new.id == "unused"
        assert updated.tool_calls and updated.tool_calls[0].id == new.id
        assert (await tx.tool_calls.get(new.id)).turn_id == "turn"
