"""An actual close cannot justify retiring a different or inconsistent projection."""

from dataclasses import replace
from unittest.mock import AsyncMock

import pytest
from temporalio.exceptions import ApplicationError
from worker_fixtures import context

from actant.runtime.temporal.activities import runs
from actant.runtime.temporal.types import StartRunInput
from actant.runtime.types.threads import RunStatus


@pytest.mark.parametrize("corrupt", ["generation", "terminal"])
async def test_replacement_fails_closed_on_inconsistent_evidence(stores, monkeypatch, corrupt):
    acts = runs.RunActivities(context(stores))
    await acts.start_run(StartRunInput("a", "t", "first", 5))
    async with stores.thread_transaction("a", "t") as tx:
        if corrupt == "generation":
            original = await tx.receipts.get("generation", "first")
            assert original
            await tx.receipts.put(replace(original, data={**original.data, "number": 7}))
        else:
            await tx.runs.finish("first", RunStatus.IDLE)
    monkeypatch.setattr(runs, "can_replace", AsyncMock(return_value=True))
    with pytest.raises(ApplicationError, match="inconsistent"):
        await acts.start_run(StartRunInput("a", "t", "next", 5))
    assert (await stores.threads.get("a", "t")).active_run_id == "first"
    assert [row.id for row in await stores.runs.list_for_thread("a", "t")] == ["first"]
    async with stores.thread_transaction("a", "t") as tx:
        assert not await tx.receipts.get("completion", "first")
