"""Only an active, consistent run may receive an answer at its pinned workflow."""

from dataclasses import replace
from unittest.mock import AsyncMock, Mock

import pytest
from test_stop_commit import active

from actant.runtime import resolutions
from actant.runtime.exceptions import ToolCallNotFoundError
from actant.runtime.interfaces.receipts import Receipt
from actant.runtime.types.threads import RunStatus, ThreadStatus
from actant.tools.calls import ToolCallRecord, ToolCallStatus


async def waiting(stores):
    runtime, handle = await active(stores)
    handle.signal = AsyncMock()
    handle.id = runtime._legacy_workflow_id("a", "t")
    handle.run_id = "exec"
    call = ToolCallRecord(
        "call", "group", "run", "a", "t", "turn", 1, "place", {}, ToolCallStatus.WAITING
    )
    await stores.tool_calls.save(call)
    return runtime, handle


async def change_owner(stores, change):
    async with stores.thread_transaction("a", "t") as tx:
        if change == "idle":
            await tx.runs.finish("run", RunStatus.IDLE)
        if change == "pointer":
            thread = await tx.threads.get("a", "t")
            thread.status = ThreadStatus.CANCELLED
            await tx.threads.update(thread)
        if change in ("execution", "generation", "number", "invalid_start"):
            row = await tx.receipts.get(
                *(
                    ("generation", "run")
                    if change in ("generation", "invalid_start")
                    else ("owner", "current")
                )
            )
            assert row
            data = {"number": 2} if change == "number" else {"execution_id": "other"}
            if change == "invalid_start":
                data = {"number": True}
            await tx.receipts.put(replace(row, data={**row.data, **data}))
        if change == "turn":
            await tx.receipts.put(Receipt("turn_head", "run", {"turn_id": "next"}, position=2))
        if change == "closing":
            await tx.receipts.put(Receipt("closing", "run", {}))


@pytest.mark.parametrize(
    "change",
    [
        "idle",
        "pointer",
        "execution",
        "generation",
        "number",
        "invalid_start",
        "turn",
        "closing",
        "control",
    ],
)
async def test_pinned_answer_requires_intact_owner_and_call(stores, change):
    runtime, handle = await waiting(stores)
    await change_owner(stores, change)
    answer = runtime.resolve_tool_call("a", "t", "call", approved=True)
    if change == "control":
        await answer
        handle.signal.assert_awaited_once()
        assert isinstance(runtime.client, Mock)
        runtime.client.get_workflow_handle.assert_called_once_with(handle.id, run_id="exec")
    else:
        with pytest.raises(ToolCallNotFoundError):
            await answer
        handle.signal.assert_not_awaited()


@pytest.mark.parametrize(
    "change",
    [
        "idle",
        "pointer",
        "generation",
        "invalid_start",
        "turn",
        "closing",
        "route",
        "candidate",
        "control",
    ],
)
async def test_recheck_legacy_answers_after_network_query(stores, monkeypatch, change):
    runtime, handle = await waiting(stores)
    monkeypatch.setattr(resolutions, "current", AsyncMock(return_value=None))

    async def query(*args):
        # Simulate state advancing while the server query is in flight.
        await change_owner(stores, change)
        if change == "route":
            handle.id = "other"
        if change == "candidate":
            handle.run_id = "other"
        return handle

    monkeypatch.setattr(resolutions, "legacy_candidate", query)
    answer = runtime.resolve_tool_call("a", "t", "call", approved=True)
    if change == "control":
        await answer
        handle.signal.assert_awaited_once()
    else:
        with pytest.raises(ToolCallNotFoundError):
            await answer
        handle.signal.assert_not_awaited()
