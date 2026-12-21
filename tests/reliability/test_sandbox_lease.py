"""A delayed release cannot follow a reused provider ID across ownership transfer."""

import asyncio
from dataclasses import replace

from types import SimpleNamespace
from unittest.mock import AsyncMock, create_autospec

import pytest

from actant.infra.sandbox.base import SandboxProvider, SandboxSpec
from actant.infra.sandbox.registry import SandboxRegistry
from actant.infra.sandbox.store import SandboxRecord


async def test_compare_and_forget_checks_every_part_of_the_lease(stores):
    store = stores.sandboxes
    first = SandboxRecord("t", "same-id", SandboxSpec(), "one", "1")
    assert await store.exchange(None, first)
    assert not await store.exchange(None, first)
    winner = replace(first, owner_id="two", lease_id="2")
    assert await store.exchange(first, winner)
    for stale in [
        first,
        replace(winner, owner_id="one"),
        replace(winner, provider_id="other"),
        replace(winner, transition="closing"),
        replace(winner, lease_id="1"),
    ]:
        assert not await store.exchange(stale, first)
        assert not await store.forget_if(stale)
    await store.forget("t")
    assert (
        await store.claim("t", expected="same-id", provider_id="stale", spec=first.spec) == winner
    )
    assert await store.forget_if(winner)
    assert await store.get("t") is None


async def test_transfer_and_close_cannot_both_win(stores):
    store = stores.sandboxes
    first = SandboxRecord("t", "shared", SandboxSpec(), "one", "1")
    assert await store.exchange(None, first)
    closing, transferred = (
        replace(first, transition="closing"),
        replace(first, owner_id="two", lease_id="2"),
    )
    results = await asyncio.gather(
        store.exchange(first, closing), store.exchange(first, transferred)
    )
    assert sum(results) == 1
    assert await store.get("t") == (closing if results[0] else transferred)
    assert not await store.forget_if(first)


async def test_close_failure_keeps_the_lease_for_a_different_worker(stores):
    live = SimpleNamespace(id="id", close=AsyncMock(side_effect=[TimeoutError, None]))
    provider = create_autospec(SandboxProvider, instance=True)
    provider.open.return_value = live
    provider.attach.return_value = live
    first, second = [SandboxRegistry({"test": provider}, stores.sandboxes) for _ in range(2)]
    await first.open("t", SandboxSpec(backend="test"))
    await first.close("t")
    pending = await stores.sandboxes.get("t")
    assert pending and pending.transition == "release" and pending.provider_id == "id"

    with pytest.raises(RuntimeError, match="reserved"):
        await second.open("t", SandboxSpec(backend="test"))
    await second.close("t")
    assert await stores.sandboxes.get("t") is None
    assert live.close.await_count == 2
    assert provider.open.await_count == 1


async def test_concurrent_retirement_is_exclusive_and_never_reaches_a_new_lease(stores):
    live = SimpleNamespace(id="same", close=AsyncMock())
    provider = create_autospec(SandboxProvider, instance=True)
    provider.attach.return_value = live
    first, other = [SandboxRegistry({"test": provider}, stores.sandboxes) for _ in range(2)]
    record = SandboxRecord("t", "same", SandboxSpec(backend="test"), "one", "1")
    assert await stores.sandboxes.exchange(None, record)
    await first.close("t")
    live.close.assert_not_awaited()
    assert sum(await asyncio.gather(first.retire(record), other.retire(record))) == 1
    new = replace(record, owner_id="two", lease_id="2")
    assert await stores.sandboxes.exchange(None, new)
    assert not await first.retire(record)
    assert await stores.sandboxes.get("t") == new
    live.close.assert_awaited_once()


@pytest.mark.parametrize("when", ["before", "during", "disconnect", "timeout", "ok"])
async def test_provider_open_requires_one_live_claim(stores, when):
    started, proceed, closed = asyncio.Event(), asyncio.Event(), asyncio.Event()
    live = SimpleNamespace(id="id", close=AsyncMock(side_effect=closed.set))
    provider = create_autospec(SandboxProvider, instance=True)

    async def slow(spec, *, sandbox_id):
        started.set()
        await proceed.wait()
        if when == "timeout":
            raise TimeoutError
        return live

    provider.open.side_effect = slow
    registry = SandboxRegistry({"test": provider}, stores.sandboxes)
    reservation = SandboxRecord("t", "", SandboxSpec(backend="test"), "one", "1", "opening")
    assert await stores.sandboxes.exchange(None, reservation)
    active = when != "before"

    async def valid():
        return active

    opening = asyncio.create_task(registry.provision(reservation, valid))
    try:
        if when != "before":
            await asyncio.wait_for(started.wait(), 5)
            with pytest.raises(RuntimeError, match="claimed"):
                await registry.provision(reservation, valid)
            active = when == "ok"
        if when == "disconnect":
            opening.cancel()
        proceed.set()
        if when == "ok":
            record = await opening
            assert await registry.use(record) is live
            live.close.assert_not_awaited()
            return
        if when == "disconnect":
            with pytest.raises(asyncio.CancelledError):
                await opening
            await asyncio.wait_for(closed.wait(), 5)
            async with asyncio.timeout(5):
                while await stores.sandboxes.get("t"):
                    await asyncio.sleep(0.01)
        elif when == "timeout":
            with pytest.raises(TimeoutError):
                await opening
            hold = await stores.sandboxes.get("t")
            assert hold and hold.transition == "unknown"
            return
        else:
            with pytest.raises(RuntimeError, match="owner closed"):
                await opening
        assert await stores.sandboxes.get("t") is None
        assert provider.open.await_count == int(when != "before")
        assert live.close.await_count == int(when != "before")
    finally:
        proceed.set()


@pytest.mark.parametrize("loss", ["before", "after", "both", "outage", "transferred"])
async def test_publish_reply_loss_rereads_the_exact_lease(stores, loss, monkeypatch, caplog):
    store = stores.sandboxes
    live = SimpleNamespace(id="provider", close=AsyncMock())
    provider = create_autospec(SandboxProvider, instance=True)
    provider.open.return_value = live
    registry = SandboxRegistry({"test": provider}, store)
    reservation = SandboxRecord("t", "", SandboxSpec(backend="test"), "one", "1", "opening")
    assert await store.exchange(None, reservation)
    exchange = store.exchange
    attempts = []

    async def fail(previous, candidate):
        if candidate.transition is not None:
            return await exchange(previous, candidate)
        attempts.append(candidate)
        if loss == "outage" or (loss in ("before", "both") and len(attempts) == 1):
            raise TimeoutError("before write")
        assert await exchange(previous, candidate)
        if loss == "transferred":
            assert await exchange(candidate, replace(candidate, owner_id="two", lease_id="2"))
        if loss != "before":
            raise TimeoutError("lost acknowledgement")
        return True

    monkeypatch.setattr(store, "exchange", fail)
    valid = AsyncMock(return_value=True)
    if loss == "outage":
        with pytest.raises(TimeoutError):
            await registry.provision(reservation, valid)
        held = await store.get("t")
        assert held and held.transition == "allocating"
        from hashlib import sha256

        assert (
            "publication_unknown lease=1 provider_fingerprint=" + sha256(b"provider").hexdigest()
            in caplog.text
        )
    elif loss == "transferred":
        with pytest.raises(RuntimeError, match="lost its lease"):
            await registry.provision(reservation, valid)
        held = await store.get("t")
        assert held and held.lease_id == "2"
    else:
        ready = await registry.provision(reservation, valid)
        assert ready.provider_id == live.id and ready == await store.get("t")
        assert await registry.use(ready) is live
    live.close.assert_not_awaited()
    assert provider.open.await_count == 1
    assert len(attempts) == (2 if loss in ("before", "both", "outage") else 1)
