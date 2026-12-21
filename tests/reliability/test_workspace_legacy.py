"""Turn an old application record into exactly one current lease before lending it."""

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from actant.infra.sandbox.base import SandboxSpec
from actant.infra.sandbox.registry import SandboxRegistry
from actant.infra.sandbox.store import InMemorySandboxStore, SandboxRecord
from actant.infra.sandbox.postgres import ActantSandboxModel
from test_registry_identity import provider_for


@pytest.mark.parametrize("fault", ["compete", "reject", "ambiguous"])
async def test_first_borrow_conditional_upgrade(stores, monkeypatch, fault):
    store = stores.sandboxes
    spec = SandboxSpec(backend="test")
    record = SandboxRecord("box", "p", spec)
    if isinstance(store, InMemorySandboxStore):
        store._records["box"] = record
    else:
        async with store.session_factory.begin() as session:
            session.add(
                ActantSandboxModel(sandbox_id="box", provider_id="p", spec={"backend": "test"})
            )
    live = SimpleNamespace(id="p", close=AsyncMock())
    provider = provider_for(live)
    first, second = (SandboxRegistry({"test": provider}, store) for _ in range(2))
    exchange = store.exchange

    async def condition(before, after):
        if fault == "reject":
            return False
        accepted = await exchange(before, after)
        if fault == "ambiguous" and accepted:
            raise TimeoutError()
        return accepted

    monkeypatch.setattr(store, "exchange", condition)
    if fault == "reject":
        with pytest.raises(RuntimeError):
            await first.attach_bound("box")
        provider.attach.assert_not_awaited()
        assert await store.get("box") == record
        return
    joined = await asyncio.gather(first.open_bound("box", spec), second.attach_bound("box"))
    assert joined[0].binding == joined[1].binding
    current = await store.get("box")
    assert current and current.lease_id and current.spec == spec and current.provider_id == "p"
    assert all(x.handle is live for x in joined)
    provider.open.assert_not_awaited()
    live.close.assert_not_awaited()


async def test_a_fresh_owner_is_not_an_upgrade(stores, monkeypatch):
    from actant.infra.sandbox import allocations
    from dataclasses import replace

    legacy = SandboxRecord("box", "p", SandboxSpec())
    store = stores.sandboxes
    successor = replace(legacy, lease_id="new")
    assert await store.exchange(None, successor)
    with pytest.raises(RuntimeError):
        await allocations.upgrade(store, legacy)
    assert await store.get("box") == successor
