"""An existing managed workspace still runs under the spec it opened with."""

from dataclasses import replace

import pytest
from test_sandbox_authority import running

from actant.runtime import resources
from actant.runtime.temporal.activities import TemporalRuntimeActivities
from actant.runtime.temporal.types import FinalizeRunInput, StartRunInput


@pytest.mark.parametrize("next_run", [True, False])
@pytest.mark.parametrize(
    "change",
    [
        {"network": True},
        {"mount": "other"},
        {"env": {"KEY": "value"}},
        {"services": {"svc": "pkg:entry"}},
        {"secrets": ("extra",)},
        {"scrub_env": ("TOKEN",)},
        {"cpu": True},
        {"push_exclude": ("tmp",)},
        {},
    ],
)
async def test_a_live_allocation_cannot_be_relabelled(stores, next_run, change):
    from actant.infra.sandbox.base import SandboxSpec

    ctx, agent, thread, provider, live = await running(
        stores, spec=SandboxSpec(backend="test", cpu=1)
    )
    assert agent.sandbox and await ctx.sandbox_for(agent, thread) is live
    original = await stores.sandboxes.get("t")
    assert original
    if next_run:
        runs = TemporalRuntimeActivities(ctx).runs
        await runs.finalize_run(FinalizeRunInput("a", "t", "run", "completed", 0))
        await runs.start_run(StartRunInput("a", "t", "next", 3))
        thread = await stores.threads.get("a", "t")

    provider.reset_mock()
    later = replace(agent, sandbox=replace(agent.sandbox, **change))
    if change:
        with pytest.raises(resources.SandboxUnavailable):
            await ctx.sandbox_for(later, thread)
        assert await stores.sandboxes.get("t") == original
        provider.attach.assert_not_awaited()
    else:
        assert await ctx.sandbox_for(later, thread) is live
    provider.open.assert_not_awaited()
    live.close.assert_not_awaited()
