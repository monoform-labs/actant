"""Faults around the terminal transaction must not strand the integration."""

from contextlib import asynccontextmanager
from unittest.mock import AsyncMock

import pytest

from actant.runtime.cancellation import record_cancelled
from actant.runtime.notifications import read_completion
from actant.runtime.temporal.activities.runs import RunActivities
from actant.runtime.temporal.types import FinalizeRunInput, StartRunInput
from actant.runtime.types.threads import RunStatus
from worker_fixtures import context


@pytest.mark.parametrize("cancel", [True, False])
async def test_terminal_state_and_event_are_one_write(stores, monkeypatch, cancel):
    hook = AsyncMock()
    runs = RunActivities(context(stores, run_completion_handler=hook))
    await runs.start_run(StartRunInput("a", "t", "run", 3))
    transaction = stores.thread_transaction

    @asynccontextmanager
    async def abort(*args):
        async with transaction(*args) as tx:
            yield tx
            if await tx.receipts.get("completion", "run"):
                raise RuntimeError("lost connection at commit")

    async def close():
        if cancel:
            await record_cancelled(stores, "a", "t", expected_run_id="run")
        else:
            await runs.finalize_run(FinalizeRunInput("a", "t", "run", "failed", 0, "busy"))

    with monkeypatch.context() as patch:
        patch.setattr(stores, "thread_transaction", abort)
        with pytest.raises(RuntimeError, match="lost connection"):
            await close()
    assert (await stores.runs.get("run")).status == RunStatus.ACTIVE
    async with transaction("a", "t") as tx:
        assert await tx.receipts.get("completion", "run") is None
    await close()
    async with transaction("a", "t") as tx:
        receipt = await tx.receipts.get("completion", "run")
        assert receipt and receipt.state == "pending" and receipt.ready_at is not None
        event = read_completion(receipt)
        assert event.delivery_id == "run"
        assert event.outcome == ("cancelled" if cancel else "failed")
        assert event.stop_reason == (None if cancel else "busy")
    hook.assert_not_awaited()


async def test_ack_loss_and_concurrent_redelivery_share_one_effect(stores):
    import asyncio

    entered, release = asyncio.Event(), asyncio.Event()
    attempts = []
    effects = {}

    async def receive(event):
        attempts.append(event.delivery_id)
        effects.setdefault(event.delivery_id, event.outcome)
        if len(attempts) == 1:
            entered.set()
            await release.wait()
            raise TimeoutError("reply lost after receiver commit")

    acts = RunActivities(context(stores, run_completion_handler=receive))
    await acts.start_run(StartRunInput("a", "t", "run", 3))
    terminal = FinalizeRunInput("a", "t", "run", "completed", 1)
    assert await acts.finalize_run(terminal)
    first = asyncio.create_task(acts.notify_run_completed(terminal))
    try:
        await asyncio.wait_for(entered.wait(), 5)
        await asyncio.wait_for(acts.notify_run_completed(terminal), 5)
        assert attempts == ["run"]
        assert not (await acts.start_run(StartRunInput("a", "t", "next", 3))).conflict
    finally:
        release.set()
    with pytest.raises(TimeoutError):
        await first
    await acts.notify_run_completed(terminal)
    await acts.notify_run_completed(terminal)
    assert attempts == ["run", "run"] and effects == {"run": "completed"}
    async with stores.thread_transaction("a", "t") as tx:
        event = await tx.receipts.get("completion", "run")
        assert event and event.state == "delivered" and event.ready_at is None
        assert (await tx.threads.get("a", "t")).active_run_id == "next"
