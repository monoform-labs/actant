"""A registry must capture what it can release before any slow cancellation work."""

from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import AsyncMock
import asyncio

import pytest
from test_registry_identity import provider_for
from worker_fixtures import wait

from actant.infra.sandbox.base import SandboxSpec
from actant.infra.sandbox.registry import SandboxRegistry


async def test_local_cancellation_cannot_redirect_close_to_a_successor(stores):
    store = stores.sandboxes
    live = SimpleNamespace(id="same", close=AsyncMock())
    provider = provider_for(live)
    registry = SandboxRegistry({"test": provider}, store)
    await registry.open("box", SandboxSpec(backend="test"))
    previous = await store.get("box")
    assert previous
    replacement = replace(previous, lease_id="next")
    started = asyncio.Event()

    async def attach(*args):
        if provider.attach.await_count == 1:
            started.set()
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                assert await store.exchange(previous, replacement)
                raise
        return live

    provider.attach.side_effect = attach
    worker = SandboxRegistry({"test": provider}, store)
    lookup = asyncio.create_task(worker.attach("box"))
    await wait(started)
    await asyncio.wait_for(worker.close("box"), 5)
    with pytest.raises(RuntimeError, match="closed while opening"):
        await lookup
    assert await store.get("box") == replacement
    live.close.assert_not_awaited()


@pytest.mark.parametrize("fault", ["none", "new", "timeout", "managed", "wrong"])
async def test_conditional_retirement_requires_the_exact_launch(stores, fault):
    store = stores.sandboxes
    live = SimpleNamespace(id="same", close=AsyncMock())
    provider = provider_for(live)
    first, second = (SandboxRegistry({"test": provider}, store) for _ in range(2))
    opened, held = await first.open_bound("box", SandboxSpec(backend="test"))
    original = await store.get("box")
    assert original
    assert opened is live
    if fault == "wrong":
        with pytest.raises(ValueError):
            await second.close_checked("another", binding=held)
        live.close.assert_not_awaited()
        return
    if fault in ("new", "managed"):
        successor = replace(
            original, lease_id="next", owner_id="managed" if fault == "managed" else None
        )
        assert await store.exchange(original, successor)
        assert not await second.close_checked("box", binding=held)
        assert await store.get("box") == successor
        live.close.assert_not_awaited()
        return
    if fault == "timeout":
        live.close.side_effect = [TimeoutError("private-detail"), None]
        assert not await second.close_checked("box", binding=held)
        assert await store.get("box") == replace(original, transition="release")
    assert await second.close_checked("box", binding=held)
    assert await second.close_checked("box", binding=held)
    assert live.close.await_count == (2 if fault == "timeout" else 1)
    assert await store.get("box") is None


@pytest.mark.parametrize("response", [1, "yes", None, False, True])
async def test_backend_acknowledgement_is_explicit(stores, response):
    class Handle:
        id = "provider"

        async def close_checked(self):
            return response

    registry = SandboxRegistry({"test": provider_for(Handle())}, stores.sandboxes)
    await registry.open("box", SandboxSpec(backend="test"))
    assert await registry.close_checked("box") == (response is True)
    current = await stores.sandboxes.get("box")
    if response is True:
        assert current is None
    else:
        assert current and current.transition == "release"


async def test_receipt_survives_a_refresh_but_not_reuse(stores, monkeypatch):
    from test_registry_identity import provider_for

    provider = provider_for(SimpleNamespace(id="same", close=AsyncMock()))
    registry = SandboxRegistry({"test": provider}, stores.sandboxes)
    original = await registry.open_bound("box", SandboxSpec(backend="test"))
    provider.attach.return_value = SimpleNamespace(id="same", close=AsyncMock())
    monkeypatch.setattr("actant.infra.sandbox.registry.VERIFIED_FOR_S", 0)
    refresh = await registry.attach_bound("box")
    assert refresh.handle is not original.handle
    assert original.binding == refresh.binding
    await registry.check_binding(original.binding, original.handle)
    assert await registry.close_checked("box", binding=original.binding)

    next_box = await registry.open_bound("box", SandboxSpec(backend="test"))
    assert next_box.binding != original.binding
    with pytest.raises(RuntimeError):
        await registry.check_binding(original.binding, original.handle)
    assert not await registry.close_checked("box", binding=original.binding)
    assert await registry.close_checked("box", binding=next_box.binding)
