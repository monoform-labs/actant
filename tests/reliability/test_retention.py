"""Retention can remove a run row independently of its active owner and receipts."""

import pytest
from sqlalchemy import delete
from worker_fixtures import context

from actant.runtime import admission
from actant.runtime.cancellation import record_cancelled
from actant.runtime.notifications import read_completion
from actant.runtime.stores.in_memory import InMemoryRunStore
from actant.runtime.stores.postgres.models import ActantRunModel
from actant.runtime.temporal.activities import runs
from actant.runtime.temporal.types import (
    FinalizeRunInput,
    InboundMessage,
    StartRunInput,
    ThreadInput,
)


async def prune(stores, run_id):
    if isinstance(stores.runs, InMemoryRunStore):
        del stores.runs._runs[run_id]
    else:
        async with stores.runs.session_factory.begin() as session:
            await session.execute(delete(ActantRunModel).where(ActantRunModel.run_id == run_id))


@pytest.mark.parametrize(
    ("how", "expected"),
    [
        ("cancel", "cancelled"),
        ("replacement", "failed"),
        ("failed", "failed"),
        ("completed", "failed"),
        ("cancelled", "cancelled"),
    ],
)
async def test_active_owner_outlives_the_run_row(stores, monkeypatch, how, expected):
    async with stores.thread_transaction("a", "t") as tx:
        receipt, _ = await admission.accept(
            tx, ThreadInput("a", "t"), InboundMessage("work"), scope="", workflow_id="wf"
        )
        row = await tx.receipts.get("inbox", receipt.request_id)
        assert row
        message = admission.decode(tx, row).message
    activities = runs.RunActivities(context(stores))
    await activities.start_run(StartRunInput("a", "t", "old", 3, opening=[message]))
    await prune(stores, "old")
    if how == "cancel":
        assert await record_cancelled(stores, "a", "t", expected_run_id="old")
    elif how == "replacement":
        from unittest.mock import AsyncMock

        monkeypatch.setattr(runs, "can_replace", AsyncMock(return_value=True))
        assert not (await activities.start_run(StartRunInput("a", "t", "new", 3))).conflict
    else:
        await activities.finalize_run(FinalizeRunInput("a", "t", "old", how, 0))
    await activities.finalize_run(FinalizeRunInput("a", "t", "old", "completed", 1))
    async with stores.thread_transaction("a", "t") as tx:
        stored = await tx.receipts.get("completion", "old")
        assert stored and read_completion(stored).outcome == expected
        original = await admission.lookup(tx, receipt.request_id)
        assert original and original.state.value == expected
        assert (await tx.threads.get("a", "t")).active_run_id == (
            "new" if how == "replacement" else None
        )
    with pytest.raises(KeyError):
        await stores.runs.get("old")
