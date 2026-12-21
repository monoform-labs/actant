"""One allocation per shared key, even with multiple workers and provider ID reuse."""

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock
import pytest
from worker_fixtures import wait
from test_registry_identity import provider_for

from actant.infra.sandbox.base import SandboxSpec
from actant.infra.sandbox.registry import SandboxRegistry
from actant.infra.sandbox.store import SandboxRecord


@pytest.mark.parametrize("prior", [False, True])
@pytest.mark.parametrize("fault", ["none", "timeout", "lost", "disconnect"])
async def test_one_provider_request_across_workers(stores, monkeypatch, prior, fault):
    started, proceed = asyncio.Event(), asyncio.Event()
    live = SimpleNamespace(id="shared", close=AsyncMock())
    store = stores.sandboxes
    provider = provider_for(live)
    spec = SandboxSpec(backend="test", restore_timeout_s=5)
    if prior:
        assert await store.exchange(None, SandboxRecord("box", "old", spec, lease_id="last"))

    async def attach(spec, key):
        if key == "old":
            raise KeyError(key)
        return live

    async def allocate(spec, *, sandbox_id):
        started.set()
        await wait(proceed)
        if fault == "timeout":
            raise TimeoutError("answer lost")
        return live

    exchange = store.exchange

    async def lost(previous, candidate):
        won = await exchange(previous, candidate)
        if won and fault == "lost" and candidate.provider_id == "shared":
            raise TimeoutError("reply lost")
        return won

    monkeypatch.setattr(store, "exchange", lost)
    provider.attach.side_effect = attach
    provider.open.side_effect = allocate
    registries = [SandboxRegistry({"test": provider}, store) for _ in range(4)]

    async def open_once(registry):
        return await (registry.attach("box") if prior else registry.open("box", spec))

    first = asyncio.create_task(open_once(registries[0]))
    try:
        await wait(started)
        held = await store.get("box")
        if fault == "disconnect":
            first.cancel()
        others = [asyncio.create_task(open_once(r)) for r in registries[1:]]
        await asyncio.sleep(0)
    finally:
        proceed.set()

    results = await asyncio.wait_for(asyncio.gather(first, *others, return_exceptions=True), 10)
    assert held and held.transition == "allocating" and held.lease_id and not held.owner_id
    assert provider.open.await_count == 1
    live.close.assert_not_awaited()
    current = await store.get("box")
    assert current and current.lease_id == held.lease_id
    if fault == "timeout":
        assert current.transition == "unknown" and not current.provider_id
        assert all(isinstance(r, (RuntimeError, TimeoutError)) for r in results)
        with pytest.raises(RuntimeError):
            await registries[1].open("box", spec)
        assert provider.open.await_count == 1
    else:
        assert current.provider_id == "shared" and not current.transition
        if fault == "disconnect":
            assert isinstance(results.pop(0), asyncio.CancelledError)
        assert all(r is live for r in results)


@pytest.mark.parametrize("race", ["peer", "owner", "give_up"])
async def test_two_claimants_cannot_follow_an_unrelated_reopen(stores, monkeypatch, race):
    store = stores.sandboxes
    live = SimpleNamespace(id="shared", close=AsyncMock())
    provider = provider_for(live)
    spec = SandboxSpec(backend="test", restore_timeout_s=0.05 if race == "give_up" else 5.0)
    first = SandboxRecord("box", "old", spec, lease_id="last")
    assert await store.exchange(None, first)
    registry = SandboxRegistry({"test": provider}, store)

    async def attach(spec, key):
        if key == "old":
            raise KeyError(key)
        return live

    provider.attach.side_effect = attach
    exchange = store.exchange

    async def contest(before, candidate):
        assert before == first
        if race == "give_up":
            assert await exchange(before, candidate)
        else:
            assert await exchange(
                before,
                SandboxRecord(
                    "box",
                    "shared",
                    spec,
                    lease_id="successor" if race == "owner" else candidate.lease_id,
                ),
            )
        return False

    monkeypatch.setattr(store, "exchange", contest)
    if race == "peer":
        assert await registry.attach("box") is live
    else:
        with pytest.raises(TimeoutError if race == "give_up" else RuntimeError):
            await asyncio.wait_for(registry.attach("box"), 2)
    assert provider.attach.await_count == (2 if race == "peer" else 1)
    provider.open.assert_not_awaited()
    live.close.assert_not_awaited()
    current = await store.get("box")
    assert current and (
        current.transition == "allocating"
        if race == "give_up"
        else current.provider_id == "shared"
    )
