"""Retried stop requests keep the original input or generation."""

import asyncio

import pytest

from actant.runtime import admission, stops
from actant.runtime.temporal.types import InboundMessage, ThreadInput
from actant.runtime.types.threads import ThreadStatus


async def _stage(tx, text):
    return (
        await admission.accept(
            tx, ThreadInput("a", "t"), InboundMessage(text), scope="q", workflow_id="w"
        )
    )[0]


async def _select(tx, key, request=None):
    return await stops.select(tx, operation_id=key, request_id=request, workflow_id="w", scope="q")


async def test_default_selects_oldest_pending_and_cannot_follow_a_successor(stores):
    async with stores.thread_transaction("a", "t") as tx:
        first, second = await _stage(tx, "1"), await _stage(tx, "2")

    async def cancel():
        async with stores.thread_transaction("a", "t") as tx:
            return await _select(tx, "retry")

    original, retry = await asyncio.gather(cancel(), cancel())
    assert original == retry and original.state == stops.CancellationState.CONFIRMED
    assert original.targeted_requests == (first.request_id,)
    async with stores.thread_transaction("a", "t") as tx:
        assert await admission.lookup(tx, second.request_id) == second
        with pytest.raises(ValueError):
            await _select(tx, "retry", second.request_id)
        assert (
            await _select(tx, "back", first.request_id)
        ).state == stops.CancellationState.ALREADY_FINISHED
        with pytest.raises(KeyError):
            await _select(tx, "typo", "unknown")
        assert await stops.lookup(tx, "typo") is None
        assert (await _select(tx, "next", second.request_id)).terminal
        assert (await tx.threads.get("a", "t")).status == ThreadStatus.CANCELLED


async def test_active_owner_and_specific_queued_successor_are_separate_targets(stores):
    async with stores.thread_transaction("a", "t") as tx:
        thread = await tx.threads.get("a", "t")
        thread.active_run_id, thread.status = "run", ThreadStatus.ACTIVE
        await tx.threads.update(thread)
        first, second = await _stage(tx, "1"), await _stage(tx, "2")
        row = await tx.receipts.get("inbox", first.request_id)
        assert row
        await admission.claim(
            tx,
            [admission.decode(tx, row).message],
            run_id="run",
            generation=1,
            execution_id="exec",
        )
        selected = await _select(tx, "now")
        assert selected.active and selected.targeted_requests == (first.request_id,)
        assert selected.run_id == "run" and selected.state == stops.CancellationState.REQUESTED
        specific = await _select(tx, "specific", second.request_id)
        assert specific.terminal and specific.targeted_requests == (second.request_id,)
        assert (await tx.threads.get("a", "t")).status == ThreadStatus.ACTIVE
        thread.active_run_id = "next"
        await tx.threads.update(thread)
    async with stores.thread_transaction("a", "t") as tx:
        assert await _select(tx, "now") == selected
