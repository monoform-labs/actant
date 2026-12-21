"""An owner may request close from another process before open answers."""

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from test_registry_identity import provider_for
from worker_fixtures import wait

from actant.infra.sandbox.base import SandboxSpec
from actant.infra.sandbox.registry import SandboxRegistry


@pytest.mark.parametrize(
    "phase", ["during", "before_commit", "after_commit", "outage", "failed_close"]
)
async def test_remote_close_survives_late_provider_outcomes(stores, monkeypatch, phase):
    store = stores.sandboxes
    entered, go = asyncio.Event(), asyncio.Event()
    handle = SimpleNamespace(id="live", close=AsyncMock())
    if phase == "failed_close":
        handle.close.side_effect = [TimeoutError, None]
    provider = provider_for(handle)
    first, other = (SandboxRegistry({"test": provider}, store) for _ in range(2))
    spec = SandboxSpec(backend="test")

    async def pause():
        entered.set()
        await wait(go)

    async def slow(*args, **kwargs):
        if phase not in ("before_commit", "after_commit"):
            await pause()
        if phase == "outage":
            raise TimeoutError()
        return handle

    provider.open.side_effect = slow
    exchange = store.exchange

    async def hold(previous, candidate):
        if candidate.transition is not None:
            return await exchange(previous, candidate)
        if phase == "before_commit":
            await pause()
        result = await exchange(previous, candidate)
        if phase == "after_commit":
            await pause()
        return result

    monkeypatch.setattr(store, "exchange", hold)
    request = asyncio.create_task(first.open("box", spec))
    try:
        await wait(entered)
        await other.close("box")
    finally:
        go.set()
    (result,) = await asyncio.gather(request, return_exceptions=True)
    assert isinstance(result, (RuntimeError, TimeoutError))
    assert "box" not in first._live
    held = await store.get("box")
    if phase == "outage":
        assert held and held.transition == "unknown"
        with pytest.raises(RuntimeError):
            await other.open("box", spec)
        handle.close.assert_not_awaited()
    else:
        handle.close.assert_awaited_once()
        if phase == "failed_close":
            assert held and held.provider_id == "live" and held.transition == "release"
            await other.close("box")
            assert handle.close.await_count == 2
        assert await store.get("box") is None
    assert provider.open.await_count == 1


@pytest.mark.parametrize("first_to_commit", ["reserve", "publish"])
async def test_close_selects_only_the_claim_it_observed(stores, monkeypatch, first_to_commit):
    store = stores.sandboxes
    handle = SimpleNamespace(id="live", close=AsyncMock())
    provider = provider_for(handle)
    opener, closer = (SandboxRegistry({"test": provider}, store) for _ in range(2))
    selected, complete, published = asyncio.Event(), asyncio.Event(), asyncio.Event()

    exchange = store.exchange

    async def hold(previous, candidate):
        if candidate.transition == "abandon" and first_to_commit == "publish":
            complete.set()
            await wait(published)
        result = await exchange(previous, candidate)
        if candidate.transition == "allocating" and first_to_commit == "reserve":
            selected.set()
            await wait(complete)
        if not candidate.transition:
            published.set()
        return result

    async def slow(*args, **kwargs):
        selected.set()
        await wait(complete)
        return handle

    monkeypatch.setattr(store, "exchange", hold)
    provider.open.side_effect = slow
    request = asyncio.create_task(opener.open("box", SandboxSpec(backend="test")))
    try:
        await wait(selected)
        await closer.close("box")
    finally:
        complete.set()
    (result,) = await asyncio.gather(request, return_exceptions=True)
    assert await store.get("box") is None
    if first_to_commit == "reserve":
        assert isinstance(result, RuntimeError)
        provider.open.assert_not_awaited()
        handle.close.assert_not_awaited()
    else:
        # A published handle can escape before the close commits.
        assert result is handle or isinstance(result, RuntimeError)
        handle.close.assert_awaited_once()


async def test_local_close_during_commit_cannot_lose_a_known_handle(stores, monkeypatch):
    store = stores.sandboxes
    handle = SimpleNamespace(id="live", close=AsyncMock())
    provider = provider_for(handle)
    entered, abandoned, proceed, finished = (
        asyncio.Event(),
        asyncio.Event(),
        asyncio.Event(),
        asyncio.Event(),
    )
    registry = SandboxRegistry({"test": provider}, store)
    exchange = store.exchange
    forget = store.forget_if

    async def hold(previous, candidate):
        if candidate.transition is None:
            entered.set()
            await wait(proceed)
        won = await exchange(previous, candidate)
        if won and candidate.transition == "abandon":
            abandoned.set()
        return won

    async def observed(record):
        result = await forget(record)
        if result:
            finished.set()
        return result

    monkeypatch.setattr(store, "exchange", hold)
    monkeypatch.setattr(store, "forget_if", observed)
    opening = asyncio.create_task(registry.open("box", SandboxSpec(backend="test")))
    await wait(entered)
    close = asyncio.create_task(registry.close_checked("box"))
    try:
        await wait(abandoned)
        await asyncio.sleep(0)
    finally:
        proceed.set()
    result, closed = await asyncio.gather(opening, close, return_exceptions=True)
    assert isinstance(result, RuntimeError)
    assert isinstance(closed, bool)
    await asyncio.wait_for(finished.wait(), 2)
    handle.close.assert_awaited_once()
    assert await store.get("box") is None
