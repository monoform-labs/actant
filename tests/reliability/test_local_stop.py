"""A local worker can supply only the cleanup evidence it has actually earned."""

from unittest.mock import AsyncMock

import pytest
from worker_fixtures import context

from actant.runtime import stops
from actant.runtime.local import LocalThreadRuntime
from actant.runtime.temporal.types import ApplyThreadCancellationInput, InboundMessage, ThreadInput


@pytest.mark.parametrize("mode", ["all", "unfinished", "missing", "error"])
@pytest.mark.parametrize("external", [False, True])
async def test_local_stop_needs_generation_specific_descendant_evidence(stores, mode, external):
    async def gate(turn):
        async with stores.thread_transaction("a", "t") as tx:
            await stops.select(
                tx, operation_id="local", request_id=None, workflow_id="wf", scope=""
            )
        return "late"

    legacy = AsyncMock()
    descendants = AsyncMock(return_value=mode == "all")
    if mode == "error":
        descendants.side_effect = OSError("offline")
    delivered = AsyncMock()
    runtime = LocalThreadRuntime(
        context(
            stores,
            turn_gate=gate,
            cancel_children=legacy,
            cancel_descendants=None if mode == "missing" else descendants,
            run_completion_handler=delivered,
        )
    )
    result = await runtime.run(
        ThreadInput("a", "t", sandbox_id="shared" if external else None), [InboundMessage("go")]
    )
    assert result.outcome == "cancelled"
    [run] = await stores.runs.list_for_thread("a", "t")
    delivered.assert_awaited_once()
    legacy.assert_not_awaited()
    if mode != "missing":
        descendants.assert_awaited_once_with(ApplyThreadCancellationInput("a", "t", run.id))
    async with stores.thread_transaction("a", "t") as tx:
        row = await stops.lookup(tx, "local")
        assert row and row.acknowledged and row.cleanup_complete
        assert row.descendants_complete == (mode == "all")
        assert (row.state == "confirmed") == (mode == "all")
        if mode in ("unfinished", "error"):
            assert row.state == "unresolved"
