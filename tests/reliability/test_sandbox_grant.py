"""Re-reading a displaced thread is no proof its new sandbox belongs to this run."""

from dataclasses import replace

import pytest
from test_sandbox_authority import running

from actant.infra.sandbox import SandboxAccess
from actant.runtime import resources
from actant.runtime.temporal.activities import TemporalRuntimeActivities
from actant.runtime.temporal.types import ApplyThreadCancellationInput


@pytest.mark.parametrize("external", [False, True])
@pytest.mark.parametrize("change", ["other", "access", "mode"])
async def test_an_edited_projection_cannot_authorize_the_next_tool(stores, external, change):
    ctx, agent, thread, provider, live = await running(stores, external)
    assert agent.sandbox and ctx.sandboxes
    await ctx.sandboxes.open("other", agent.sandbox)
    provider.reset_mock()
    if change == "other":
        thread = replace(thread, sandbox_id="other")
    elif change == "mode":
        thread = replace(thread, sandbox_id=None if external else "other")
    else:
        thread = replace(thread, sandbox_access=SandboxAccess("new"))
    await stores.threads.update(thread)
    with pytest.raises(resources.SandboxUnavailable):
        await ctx.sandbox_for(agent, await stores.threads.get("a", "t"))
    provider.open.assert_not_awaited()
    provider.attach.assert_not_awaited()
    live.close.assert_not_awaited()


@pytest.mark.parametrize("external", [False, True])
async def test_cancellation_retires_the_actual_opening_even_if_projection_changes(
    stores, external
):
    ctx, agent, thread, _, live = await running(stores, external)
    assert await ctx.sandbox_for(agent, thread) is live
    await stores.threads.update(replace(thread, sandbox_id=None if external else "other"))
    await TemporalRuntimeActivities(ctx).threads.apply_thread_cancellation(
        ApplyThreadCancellationInput("a", "t", "run")
    )
    async with stores.thread_transaction("a", "t") as tx:
        row = await tx.receipts.get("retirement", "run")
        assert row and row.state == ("external" if external else "released")
    assert not await stores.sandboxes.get("t")
    assert live.close.await_count == int(not external)
    if external:
        assert await stores.sandboxes.get("shared")
