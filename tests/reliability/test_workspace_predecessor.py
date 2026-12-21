"""A handover must prove the previous owner's identity and disposition."""

from dataclasses import replace

import pytest
from test_effect_claims import claim
from test_sandbox_authority import running

from actant.runtime import resources, effects
from actant.runtime.cancellation import record_cancelled
from actant.runtime.temporal.activities import TemporalRuntimeActivities
from actant.runtime.temporal.types import FinalizeRunInput, StartRunInput
from actant.tools.base import ToolResult
from actant.tools.calls import ToolCallRecord, ToolCallStatus


@pytest.mark.parametrize(
    "prior",
    [
        "wrong_run",
        "negative",
        "legacy_id",
        "missing",
        "reused",
        "review",
        "settled",
        "no_completion",
        "cancelling",
        "unverified",
        "ok",
    ],
)
async def test_transfer_requires_a_known_settled_predecessor(stores, monkeypatch, prior):
    ctx, agent, thread, provider, live = await running(stores)
    assert await ctx.sandbox_for(agent, thread) is live
    original = await stores.sandboxes.get("t")
    assert original and original.owner_id
    runs = TemporalRuntimeActivities(ctx).runs
    if prior in ("review", "settled"):
        record = ToolCallRecord(
            "call", "group", "run", "a", "t", "turn", 1, "echo", {}, ToolCallStatus.RUNNING
        )
        await stores.tool_calls.save(record)
        setup = await claim(stores, record)
        assert setup
        invoked = await effects.begin(stores, record, setup)
        assert invoked and await effects.finish(
            stores, record, invoked, ToolResult.fail("lost"), uncertain=True
        )
        if prior == "settled":
            async with stores.thread_transaction("a", "t") as tx:
                await effects.record_verdict(
                    tx, "call", operation_id=invoked.operation_id, applied=True, evidence="check/1"
                )
    if prior == "cancelling":
        assert await record_cancelled(stores, "a", "t", expected_run_id="run")
    else:
        await runs.finalize_run(FinalizeRunInput("a", "t", "run", "completed", 0))
    await runs.start_run(StartRunInput("a", "t", "next", 3))
    thread = await stores.threads.get("a", "t")
    assert thread.active_run_id == "next"

    changes = {
        "wrong_run": resources.Owner("a", "t", "other", 1).id,
        "reused": resources.Owner("a", "t", "next", 1).id,
        "negative": resources.Owner("a", "t", "run", -1).id,
        "legacy_id": original.owner_id.replace('"generation":1', '"generation":true'),
    }
    if prior in changes:
        changed = replace(original, owner_id=changes[prior])
        assert await stores.sandboxes.exchange(original, changed)
        original = changed
    if prior in ("missing", "no_completion", "unverified"):
        async with stores.thread_transaction("a", "t") as tx:
            get = type(tx.receipts).get

        async def altered(self, kind, key):
            row = await get(self, kind, key)
            if key == "run" and kind == ("generation" if prior == "missing" else "completion"):
                return replace(row, position=9) if prior == "unverified" and row else None
            return row

        monkeypatch.setattr(type(tx.receipts), "get", altered)

    provider.reset_mock()
    if prior in ("ok", "settled"):
        assert await ctx.sandbox_for(agent, thread) is live
        assert (await stores.sandboxes.get("t")).owner_id == resources.Owner(
            "a", "t", "next", 2
        ).id
    else:
        with pytest.raises(resources.SandboxUnavailable):
            await ctx.sandbox_for(agent, thread)
        provider.attach.assert_not_awaited()
        assert await stores.sandboxes.get("t") == original
    provider.open.assert_not_awaited()
    live.close.assert_not_awaited()
