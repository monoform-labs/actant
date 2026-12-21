"""Check the frozen subject and delivery route even when an old run has closed."""

from dataclasses import replace
from unittest.mock import AsyncMock

import pytest
from temporalio.testing import ActivityEnvironment
from test_retention import prune
from worker_fixtures import context

from actant.runtime.temporal.activities.runs import RunActivities
from actant.runtime.temporal.types import FinalizeRunInput, StartRunInput


@pytest.mark.parametrize(
    "change",
    [
        "agent_id",
        "thread_id",
        "run_id",
        "position",
        "scope",
        "outcome",
        "status",
        "reason",
        "pruned",
        "successor",
        "valid",
    ],
)
async def test_a_displaced_notice_is_not_delivered_or_acknowledged(stores, change):
    receive = AsyncMock()
    runs = RunActivities(context(stores, run_completion_handler=receive))
    await runs.start_run(StartRunInput("a", "t", "r", 4))
    terminal = FinalizeRunInput("a", "t", "r", "failed", 0, "offline")
    assert await runs.finalize_run(terminal)
    if change == "successor":
        await runs.start_run(StartRunInput("a", "t", "next", 4))
    if change == "pruned":
        await prune(stores, "r")
    async with stores.thread_transaction("a", "t") as tx:
        row = await tx.receipts.get("completion", "r")
        assert row is not None
        if change in {"scope", "position"}:
            row = replace(row, **{change: 9 if change == "position" else "other"})
        if change in {"agent_id", "thread_id", "run_id", "outcome", "status", "reason"}:
            event = dict(row.data["event"])
            key = {"status": "outcome", "reason": "stop_reason"}.get(change, change)
            event[key] = "completed" if change == "status" else "other"
            row = replace(row, data={**row.data, "event": event})
        await tx.receipts.put(row)
    await runs.notify_run_completed(terminal)
    valid = change in {"pruned", "successor", "valid"}
    assert receive.await_count == int(valid)
    async with stores.thread_transaction("a", "t") as tx:
        saved = await tx.receipts.get("completion", "r")
        if valid:
            assert saved and saved.state == "delivered"
        else:
            assert row == saved


@pytest.mark.parametrize(
    "change", ["workflow_id", "workflow_run_id", "task_queue", "namespace", "local", "valid"]
)
async def test_direct_delivery_must_come_from_the_original_execution(stores, change):
    receive = AsyncMock()
    runs = RunActivities(context(stores, run_completion_handler=receive))
    owner = ActivityEnvironment()
    await owner.run(runs.start_run, StartRunInput("a", "t", "r", 3))
    terminal = FinalizeRunInput("a", "t", "r", "completed", 0)
    assert await owner.run(runs.finalize_run, terminal)
    other = ActivityEnvironment()
    other.info = replace(
        owner.info, activity_type="notify_run_completed", workflow_type="AgentThreadWorkflow"
    )
    if change == "local":
        await runs.notify_run_completed(terminal)
    else:
        if change != "valid":
            other.info = replace(other.info, **{change: "other"})
        await other.run(runs.notify_run_completed, terminal)
    assert receive.await_count == int(change == "valid")
    await owner.run(runs.notify_run_completed, terminal)
    receive.assert_awaited_once()
