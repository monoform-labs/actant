"""A receiver must verify the same committed identity, even across workflow close."""

import pytest

from actant.runtime import admission
from actant.runtime.temporal.activities.runs import RunActivities
from actant.runtime.temporal.types import (
    FinalizeRunInput,
    InboundMessage,
    RunTurnInput,
    StartRunInput,
    ThreadInput,
)
from worker_fixtures import context


@pytest.mark.parametrize("held", [False, True])
async def test_claim_at_open_and_reordered_delivery_after_close(stores, held):
    async def gate(_):
        return "no credit" if held else None

    ctx = context(stores, turn_gate=gate)
    runs = RunActivities(ctx)
    messages = []
    async with stores.thread_transaction("a", "t") as tx:
        for text in ("first", "second"):
            original, _ = await admission.accept(
                tx,
                ThreadInput("a", "t"),
                InboundMessage(text),
                scope="",
                workflow_id="w",
            )
            row = await tx.receipts.get("inbox", original.request_id)
            assert row is not None
            messages.append(admission.decode(tx, row).message)

    start = StartRunInput("a", "t", "r", 3, opening=[messages[1]])
    started = await runs.start_run(start)
    assert started.opening == messages
    assert (await runs.start_run(start)) == started
    turn = await runs.run_turn(RunTurnInput("a", "t", "r", "turn", 1, messages))
    assert turn.held == held
    await runs.finalize_run(
        FinalizeRunInput(
            "a", "t", "r", "exhausted" if held else "completed", 0 if held else 1, turn.stop_reason
        )
    )
    ctx.resolve_agent = None
    assert (await runs.start_run(StartRunInput("a", "t", "late", 3, opening=messages))).skipped
    assert len(await stores.runs.list_for_thread("a", "t")) == 1
    async with stores.thread_transaction("a", "t") as tx:
        receipts = [admission.decode(tx, r).receipt for r in await tx.receipts.ordered("inbox")]
        assert len(receipts) == 2
        for result in receipts:
            assert result.terminal and result.run_id == "r" and result.turn_id == "turn"
            assert result.state.value == ("held" if held else "completed")
            assert result.reason == turn.stop_reason


async def test_interleaved_claim_recovers_the_same_batch_and_requeues_unseen_suffix(stores):
    from dataclasses import replace

    from actant.runtime.temporal.activities.threads import ThreadActivities
    from actant.runtime.temporal.types import ClaimInboxInput

    ctx = context(stores)
    runs, threads = RunActivities(ctx), ThreadActivities(ctx)
    await runs.start_run(StartRunInput("a", "t", "r", 3))
    initial = RunTurnInput("a", "t", "r", "turn", 1, [InboundMessage("first")])
    await runs.run_turn(initial)
    async with stores.thread_transaction("a", "t") as tx:
        second, _ = await admission.accept(
            tx, ThreadInput("a", "t"), InboundMessage("second"), scope="", workflow_id="w"
        )
        row = await tx.receipts.get("inbox", second.request_id)
        assert row is not None
        offered = [admission.decode(tx, row).message]
    payload = ClaimInboxInput("a", "t", "r", "batch", offered)
    assert await threads.claim_inbox(payload) == offered
    assert await threads.claim_inbox(payload) == offered
    assert not await threads.claim_inbox(replace(payload, batch_id="other"))
    expanded = replace(initial, compacted=True, new_messages=[*initial.new_messages, *offered])
    assert (await runs.run_turn(expanded)).unconsumed == 1
    await runs.finalize_run(FinalizeRunInput("a", "t", "r", "completed", 1))
    async with stores.thread_transaction("a", "t") as tx:
        assert await admission.available(tx, offered) == offered


@pytest.mark.parametrize("delay", [False, True], ids=["before-start", "during-resolution"])
async def test_withdrawal_disarms_an_in_flight_start(stores, delay):
    import asyncio

    ctx = context(stores)
    entered, release = asyncio.Event(), asyncio.Event()
    resolver = ctx.resolve_agent
    assert resolver is not None

    async def slow(*args, **kwargs):
        entered.set()
        await release.wait()
        return await resolver(*args, **kwargs)

    ctx.resolve_agent = slow
    runs = RunActivities(ctx)
    async with stores.thread_transaction("a", "t") as tx:
        receipt, _ = await admission.accept(
            tx, ThreadInput("a", "t"), InboundMessage("first"), scope="q", workflow_id="w"
        )
        row = await tx.receipts.get("inbox", receipt.request_id)
        assert row
        payload = StartRunInput("a", "t", "r", 3, opening=[admission.decode(tx, row).message])
    task = asyncio.create_task(runs.start_run(payload)) if delay else None
    try:
        if task:
            await asyncio.wait_for(entered.wait(), 3)
        async with stores.thread_transaction("a", "t") as tx:
            stopped = await admission.cancel_pending(tx, receipt.request_id)
            assert stopped.state == admission.SubmissionState.CANCELLED
            assert await admission.cancel_pending(tx, receipt.request_id) == stopped
    finally:
        release.set()
    result = await task if task else await runs.start_run(payload)
    assert result.skipped and result.cancelled
    assert entered.is_set() == delay
    assert not await stores.runs.list_for_thread("a", "t")
    assert not await stores.due_receipts("inbox", "q", before=1e12, limit=8)
