"""Watch a managed Temporal generation only while it owns an unfinished run."""

import asyncio
from dataclasses import replace

import pytest
from temporalio.testing import ActivityEnvironment
from worker_fixtures import PausedModel, context, wait, worker

from actant.runtime import admission
from actant.runtime.temporal.activities.runs import RunActivities
from actant.runtime.temporal.types import FinalizeRunInput, StartRunInput
from actant.runtime.temporal.workflow import AgentThreadWorkflow


async def test_claim_and_completion_schedule_and_disarm_together(stores):
    model = PausedModel()
    async with worker(context(stores, model)) as (runtime, send):
        handle = await send("question")
        try:
            await wait(model.entered[0])
            [check] = await stores.due_receipts("owner", runtime._scope, before=1e12, limit=2)
            assert (check.agent_id, check.thread_id, check.key) == ("a", "t", "current")
            assert not await stores.due_receipts("owner", "elsewhere", before=1e12, limit=2)
            async with stores.thread_transaction("a", "t") as tx:
                row = await tx.receipts.get("owner", "current")
                assert row and row.data["execution_id"] == handle.run_id
                [message] = await tx.receipts.ordered("inbox")
                assert admission.decode(tx, message).receipt.run_id == row.data["run_id"]
        finally:
            model.release_all()
            await asyncio.wait_for(handle.result(), 12)
        assert not await stores.due_receipts("owner", runtime._scope, before=1e12, limit=2)
        async with stores.thread_transaction("a", "t") as tx:
            saved = await tx.receipts.get("owner", "current")
            assert saved and saved.ready_at is None and saved.data == row.data


@pytest.mark.parametrize("outer", [False, True])
async def test_local_or_nested_activity_does_not_schedule_a_parent_workflow_check(stores, outer):
    runs = RunActivities(context(stores))
    start = StartRunInput("a", "t", "r", 1)
    if outer:
        nested = ActivityEnvironment()
        nested.info = replace(
            nested.info, workflow_type=AgentThreadWorkflow.__name__, activity_type="tool"
        )
        await nested.run(runs.start_run, start)
    else:
        await runs.start_run(start)
    async with stores.thread_transaction("a", "t") as tx:
        row = await tx.receipts.get("owner", "current")
        assert row and row.ready_at is None
    await runs.finalize_run(FinalizeRunInput("a", "t", "r", "completed", 0))
