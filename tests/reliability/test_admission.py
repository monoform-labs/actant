"""Crashes on both sides of admission and retries with and without operation identity."""

import asyncio
from dataclasses import replace

import pytest

from actant.runtime import admission
from actant.runtime.temporal.types import InboundMessage, ThreadInput


async def test_admission_rollback_and_lost_reply(stores):
    settings = ThreadInput("a", "t")
    message = InboundMessage("same", tag="tag", key="k" * 4000)

    async def accept(*, crash=False, payload=message):
        async with stores.thread_transaction("a", "t") as tx:
            result = await admission.accept(tx, settings, payload, scope="q", workflow_id="w")
            if crash:
                raise asyncio.CancelledError
            return result

    with pytest.raises(asyncio.CancelledError):
        await accept(crash=True)
    assert not await stores.due_receipts("inbox", "q", before=1e12, limit=8)
    original, created = await accept()
    assert original.position == 1 and created
    assert (await accept()) == (original, False)
    assert (await accept(payload=replace(message, key="second")))[0].position == 2
    with pytest.raises(admission.MessageConflict) as conflict:
        await accept(payload=replace(message, tag="other"))
    assert conflict.value.receipt == original
    assert len(await stores.due_receipts("inbox", "q", before=1e12, limit=8)) == 2
    async with stores.thread_transaction("a", "t") as tx:
        assert await admission.lookup(tx, original.request_id) == original


async def test_unkeyed_requests_are_unique_and_duplicate_keys_serialize(stores):
    async def admit(key):
        async with stores.thread_transaction("a", "t") as tx:
            return await admission.accept(
                tx,
                ThreadInput("a", "t"),
                InboundMessage("same", key=key),
                scope="q",
                workflow_id="w",
            )

    results = await asyncio.gather(*(admit(k) for k in ["same", None, None, "same", None]))
    assert sum(created for _, created in results) == 4
    assert results[0][0] == results[3][0]
    assert len({r.request_id for r, _ in results}) == 4
    assert sorted(r.position for r, created in results if created) == [1, 2, 3, 4]


async def test_signal_order_cannot_skip_input_or_publish_an_unseen_suffix(stores):
    settings = ThreadInput("a", "t")
    async with stores.thread_transaction("a", "t") as tx:
        messages = []
        for label in ("first", "second", "third"):
            receipt, _ = await admission.accept(
                tx, settings, InboundMessage(label), scope="q", workflow_id="w"
            )
            row = await tx.receipts.get("inbox", receipt.request_id)
            assert row is not None
            messages.append(admission.decode(tx, row).message)
        batch = await admission.available(tx, [messages[1], messages[0]])
        assert batch == messages[:2]
        await admission.claim(tx, batch, run_id="r", generation=1, execution_id="exec")
        assert not await admission.available(tx, batch)
        await admission.cover(tx, "r", "turn", batch[:1], held=False, reason=None)
        await admission.release(tx, "r", batch)
        await admission.finish(tx, "r", "completed", None)
        assert await admission.available(tx, messages) == messages[1:]
        first = await admission.lookup(tx, messages[0].request_id)
        assert first and first.terminal and first.turn_id == "turn" and first.run_id == "r"


@pytest.mark.parametrize("failure", ["withdrawn", "duplicate", "changed"])
async def test_rejected_tail_cannot_leave_a_partial_claim(stores, failure):
    from test_batch_replay import admit

    first = await admit(stores, "first")
    last = await admit(stores, "last")
    async with stores.thread_transaction("a", "t") as tx:
        if failure == "withdrawn":
            assert last.request_id is not None
            await admission.cancel_pending(tx, last.request_id)
        elif failure == "duplicate":
            last = first
        else:
            last = replace(last, content="changed")
        with pytest.raises(ValueError):
            await admission.claim(tx, [first, last], run_id="r", generation=1, execution_id="e")
        assert await admission.available(tx, [first]) == [first]
        assert not await tx.receipts.ordered("inbox", state="claimed")
