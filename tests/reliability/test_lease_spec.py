"""Lease identity includes the configuration that selected the provider."""

from dataclasses import replace

import pytest
from test_sandbox_authority import running


@pytest.mark.parametrize("act", ["exchange", "forget", "attach"])
async def test_a_stale_spec_cannot_stand_in_for_its_lease(stores, act):
    ctx, agent, thread, provider, live = await running(stores)
    assert await ctx.sandbox_for(agent, thread) is live
    store = stores.sandboxes
    held = await store.get("t")
    assert held and ctx.sandboxes
    changed = replace(held, spec=replace(held.spec, network=True))
    if act == "exchange":
        assert not await store.exchange(changed, replace(changed, transition="closing"))
    elif act == "forget":
        assert not await store.forget_if(changed)
    else:
        with pytest.raises(RuntimeError):
            await ctx.sandboxes.use(changed)
        provider.attach.assert_not_awaited()
    assert await store.get("t") == held
