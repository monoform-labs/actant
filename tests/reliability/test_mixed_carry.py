"""Only a verified inbox row can supply an identity to an older carried message."""

from dataclasses import replace

import pytest

from actant.runtime import admission
from actant.runtime.temporal.types import InboundMessage, ThreadInput


@pytest.mark.parametrize("case", ["match", "cancelled", "unknown", "conflict", "changed-wire"])
async def test_carried_retry_keeps_its_slot_and_must_be_verified(stores, case):
    prior = InboundMessage("before", key="same")
    trailing = InboundMessage("also carried", key="legacy")
    async with stores.thread_transaction("a", "t") as tx:
        receipt, _ = await admission.accept(
            tx,
            ThreadInput("a", "t"),
            replace(prior, content="other") if case == "conflict" else prior,
            scope="q",
            workflow_id="wf",
        )
        saved = await admission.accepted_message(tx, "same")
        assert saved
        actual = saved[1]
        offered = actual
        if case == "cancelled":
            await admission.cancel_pending(tx, receipt.request_id)
        if case == "unknown":
            offered = replace(actual, request_id="missing")
        if case == "changed-wire":
            offered = replace(actual, content="different")
        batch = await admission.available(tx, [prior, trailing, offered])
        result = await admission.lookup(tx, receipt.request_id)
        assert result
        if case == "cancelled":
            assert batch == [trailing]
            assert result.state == "cancelled"
        elif case in ("conflict", "unknown"):
            assert batch == [prior, trailing]
            assert result.state == ("failed" if case == "conflict" else "accepted")
        else:
            assert batch == [actual, trailing]


async def test_older_input_survives_a_lost_or_unmatched_durable_hint(stores):
    original = InboundMessage("only copy", key="original")
    unknown = replace(original, request_id="absent", position=5)
    async with stores.thread_transaction("a", "t") as tx:
        assert await admission.available(tx, [original, unknown]) == [original]
