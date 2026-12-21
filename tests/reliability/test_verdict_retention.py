"""One verdict cannot erase another outstanding operation, including after a partial restore."""

from dataclasses import replace
import pytest

from test_effect_claims import create, claim
from test_interrupted_effects import start_stop

from actant.runtime import effects, reconcile_tool_effect, stops
from actant.runtime.cancellation import record_cancelled


@pytest.mark.parametrize("action", ["acknowledge", "verdict", "another"])
@pytest.mark.parametrize("retained", ["missing", "overwritten", "old", "intact"])
async def test_still_needs_independent_evidence_for_every_known_operation(
    stores, monkeypatch, action, retained
):
    a = await create(stores)
    b = replace(a, id="other")
    await stores.tool_calls.save(b)
    for call in (a, b):
        attempt = await claim(stores, call)
        assert attempt and await effects.begin(stores, call, attempt)
    await start_stop(stores)
    await record_cancelled(stores, "a", "t")
    async with stores.thread_transaction("a", "t") as tx:
        await stops.acknowledge(tx, "run", cleanup=True, descendants=True)
        stop = await stops.lookup(tx, "stop")
        assert stop and set(stop.unresolved_calls) == {"call", "other"}
        receipt = await tx.receipts.get("effect", "other")
        assert receipt
        if retained == "overwritten":
            await tx.receipts.put(
                replace(receipt, state="failed", data={**receipt.data, "state": "failed"})
            )

    async def confirm(record):
        return await reconcile_tool_effect(
            stores,
            "a",
            "t",
            record.id,
            operation_id=effects.operation_id(record),
            applied=False,
            evidence="log/" + record.id,
        )

    with monkeypatch.context() as patch:
        if retained in ("missing", "old"):
            get = type(tx.receipts).get
            ordered = type(tx.receipts).ordered

            async def without(self, kind, key):
                if (kind, key) == ("effect", "other") or (
                    retained == "old" and kind == "effect_review"
                ):
                    return None
                return await get(self, kind, key)

            async def filtered(self, kind, **kw):
                return [
                    r
                    for r in await ordered(self, kind, **kw)
                    if (kind, r.key) != ("effect", "other")
                ]

            patch.setattr(type(tx.receipts), "get", without)
            patch.setattr(type(tx.receipts), "ordered", filtered)
        if action == "verdict":
            await confirm(a)
        key = "another" if action == "another" else "stop"
        async with stores.thread_transaction("a", "t") as locked:
            if action == "another":
                await stops.select(
                    locked, operation_id=key, request_id=None, workflow_id="wf", scope=""
                )
            if action != "verdict":
                await stops.acknowledge(locked, "run", cleanup=True, descendants=True)
            pending = await stops.lookup(locked, key)
            assert pending and pending.state == "unresolved"
            assert set(pending.unresolved_calls) == (
                {"other"} if action == "verdict" else {"call", "other"}
            )
            assert not await locked.receipts.get(stops.CANCELLATION_NOTICE, key)
    async with stores.thread_transaction("a", "t") as locked:
        await locked.receipts.put(receipt)
    await confirm(a)
    await confirm(b)
    async with stores.thread_transaction("a", "t") as locked:
        settled = await stops.lookup(locked, key)
        assert settled and settled.state == "confirmed"
