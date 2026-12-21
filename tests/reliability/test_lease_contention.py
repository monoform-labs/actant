"""A failed compare against the exact same reservation is not progress."""

from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from test_sandbox_authority import running


@pytest.mark.parametrize("stage", ["application", "reserve", "allocate", "transfer", "reopen"])
async def test_a_lease_compare_that_cannot_progress_does_not_repeat_allocation(
    stores, monkeypatch, stage
):
    from actant.runtime.temporal.activities import TemporalRuntimeActivities
    from actant.runtime.temporal.types import FinalizeRunInput, StartRunInput

    ctx, agent, thread, provider, live = await running(stores)
    assert agent.sandbox and ctx.sandboxes
    if stage == "application":
        await ctx.sandboxes.open("t", agent.sandbox)
    if stage in ("transfer", "reopen"):
        await ctx.sandbox_for(agent, thread)
        if stage == "transfer":
            runs = TemporalRuntimeActivities(ctx).runs
            await runs.finalize_run(FinalizeRunInput("a", "t", "run", "completed", 0))
            await runs.start_run(StartRunInput("a", "t", "next", 3))
            thread = await stores.threads.get("a", "t")
    ctx.sandboxes._live.clear()
    provider.reset_mock()
    candidate = SimpleNamespace(id="other", close=AsyncMock())
    provider.attach.side_effect = KeyError("gone")
    provider.open.return_value = candidate

    attempts = []
    exchange = stores.sandboxes.exchange

    async def conflict(before, after):
        if stage == "allocate" and after.transition == "opening":
            return await exchange(before, after)
        attempts.append(after)
        if len(attempts) > 3:
            raise AssertionError("unbounded retry of an unchanged comparison")
        return False

    monkeypatch.setattr(stores.sandboxes, "exchange", conflict)
    with pytest.raises(RuntimeError):
        if stage == "application":
            await ctx.sandboxes.attach("t")
        else:
            await ctx.sandbox_for(agent, thread)
    assert len(attempts) == 1
    assert provider.open.await_count == int(stage == "application")
    assert candidate.close.await_count == int(stage == "application")
    live.close.assert_not_awaited()
