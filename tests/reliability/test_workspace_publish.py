"""Another process can already have retired an allocation when its publish reply is lost."""

from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import AsyncMock
import pytest
from test_registry_identity import provider_for

from actant.infra.sandbox.registry import SandboxRegistry
from actant.infra.sandbox.store import SandboxRecord
from actant.infra.sandbox.base import SandboxSpec


@pytest.mark.parametrize("state", ["retired", "new", "outage"])
async def test_commit_loss_after_closed_handle_is_not_a_second_permission_to_close(
    stores, monkeypatch, caplog, state
):
    store = stores.sandboxes
    handle = SimpleNamespace(id="private-id", close=AsyncMock())
    provider = provider_for(handle)
    registry = SandboxRegistry({"test": provider}, store)
    reservation = SandboxRecord(
        "box", "", SandboxSpec(backend="test"), "owner", "lease", "opening"
    )
    assert await store.exchange(None, reservation)
    exchange = store.exchange

    async def lost(previous, candidate):
        if candidate.transition is not None:
            return await exchange(previous, candidate)
        if state != "outage":
            assert await exchange(previous, candidate)
            await handle.close()
            assert await store.forget_if(candidate)
            if state == "new":
                assert await exchange(
                    None, replace(candidate, lease_id="next", provider_id="different")
                )
        raise TimeoutError("private-detail")

    monkeypatch.setattr(store, "exchange", lost)
    with pytest.raises(TimeoutError if state == "outage" else RuntimeError):
        await registry.provision(reservation, AsyncMock(return_value=True))
    assert handle.close.await_count == int(state != "outage")
    assert "private-id" not in caplog.text and "private-detail" not in caplog.text
    current = await store.get("box")
    if state == "new":
        assert current and current.lease_id == "next"
    elif state == "retired":
        assert current is None
    else:
        assert current and current.transition == "allocating"
        assert "lease=lease" in caplog.text
