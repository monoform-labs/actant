"""Activity delivery across a worker upgrade, distinct from replay of a finished history."""

from unittest.mock import AsyncMock

import pytest
from actant.runtime.temporal.activities.runs import RunActivities
from actant.runtime.temporal.activities.threads import ThreadActivities
from actant.runtime.temporal.types import (
    ApplyThreadCancellationInput,
    FinalizeRunInput,
    StartRunInput,
)
from worker_fixtures import context
from temporalio.converter import DataConverter


@pytest.mark.parametrize("versioned", [False, True], ids=["legacy", "current"])
async def test_cancellation_activity_in_flight_on_upgrade(stores, versioned):
    children, sandboxes = AsyncMock(), AsyncMock()
    ctx = context(stores, cancel_children=children, sandboxes=sandboxes)
    acts = RunActivities(ctx)
    await acts.start_run(StartRunInput("a", "t", "original", 4))
    await acts.finalize_run(FinalizeRunInput("a", "t", "original", "cancelled", 0))
    raw = {"agent_id": "a", "thread_id": "t"}
    if versioned:
        raw["run_id"] = "original"
    wire = await DataConverter.default.encode([raw])
    [decoded] = await DataConverter.default.decode(wire, [ApplyThreadCancellationInput])
    await ThreadActivities(ctx).apply_thread_cancellation(decoded)
    children.assert_awaited_once_with("t")
    sandboxes.close.assert_awaited_once_with("t")


async def test_missing_id_cannot_stop_a_successor_or_guess_between_cancelled_runs(stores):
    children, sandboxes = AsyncMock(), AsyncMock()
    ctx = context(stores, cancel_children=children, sandboxes=sandboxes)
    acts = RunActivities(ctx)
    cleanup = ThreadActivities(ctx)
    old = ApplyThreadCancellationInput("a", "t")
    await acts.start_run(StartRunInput("a", "t", "first", 4))
    await acts.finalize_run(FinalizeRunInput("a", "t", "first", "cancelled", 0))
    await acts.start_run(StartRunInput("a", "t", "next", 4))
    await cleanup.apply_thread_cancellation(old)
    assert (await stores.threads.get("a", "t")).active_run_id == "next"
    await acts.finalize_run(FinalizeRunInput("a", "t", "next", "cancelled", 0))
    await cleanup.apply_thread_cancellation(old)
    children.assert_not_awaited()
    sandboxes.close.assert_not_awaited()
    async with stores.thread_transaction("a", "t") as tx:
        assert await tx.receipts.ordered("cleanup", state="unresolved")
