"""Provider calls and store readers cannot edit the spec by retaining a mapping."""

import pytest
from test_sandbox_authority import running

from actant.infra.sandbox.base import SandboxSpec
from actant.infra.sandbox.store import SandboxRecord


@pytest.mark.parametrize("write", ["claim", "exchange"])
@pytest.mark.parametrize("edit", ["caller", "reply", "lookup", "collision"])
async def test_store_snapshots_each_durable_spec(stores, write, edit):
    env = {"name": "before"}
    spec = SandboxSpec(backend="test", env=env)
    store = stores.sandboxes
    if write == "claim":
        reply = await store.claim("t", expected=None, provider_id="one", spec=spec)
    else:
        reply = SandboxRecord("t", "one", spec, "managed", "lease")
        assert await store.exchange(None, reply)
    if edit == "caller":
        env["name"] = "after"
    elif edit == "reply":
        assert isinstance(reply.spec.env, dict)
        reply.spec.env["name"] = "after"
    elif edit == "lookup":
        (await store.get("t")).spec.env["name"] = "after"
    else:
        held = await store.claim("t", expected="wrong", provider_id="two", spec=spec)
        held.spec.env["name"] = "after"
    observed = await store.get("t")
    assert observed and observed.spec.env == {"name": "before"}


@pytest.mark.parametrize("managed", [True, False])
@pytest.mark.parametrize("source", ["caller", "provider"])
async def test_an_open_has_one_spec_across_the_provider_await(stores, managed, source):
    env = {"name": "before"}
    spec = SandboxSpec(backend="test", env=env)
    ctx, agent, thread, provider, live = await running(stores, spec=spec)
    observed = []

    async def opened(spec, **kwargs):
        if source == "caller":
            env["name"] = "after"
        observed.append(dict(spec.env))
        if source == "provider":
            spec.env["name"] = "after"
        return live

    provider.open.side_effect = opened
    if managed:
        await ctx.sandbox_for(agent, thread)
    else:
        assert ctx.sandboxes
        await ctx.sandboxes.open("t", spec)
    record = await stores.sandboxes.get("t")
    assert record and record.spec.env == {"name": "before"} and observed == [{"name": "before"}]
