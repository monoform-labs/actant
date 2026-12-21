"""Only the recorded provider handle may stand for an existing allocation."""

from types import SimpleNamespace
from unittest.mock import AsyncMock, create_autospec
import pytest

from actant.infra.sandbox.base import SandboxProvider, SandboxSpec
from actant.infra.sandbox.registry import SandboxRegistry


def provider_for(handle):
    provider = create_autospec(SandboxProvider, instance=True)
    provider.open.return_value = provider.attach.return_value = handle
    return provider


@pytest.mark.parametrize("stage", ["open", "attach", "cache", "empty", "missing", "none"])
async def test_application_attachment_cannot_return_the_wrong_provider_id(stores, stage):
    live = SimpleNamespace(id="backend", close=AsyncMock())
    provider = provider_for(live)
    registry = SandboxRegistry({"test": provider}, stores.sandboxes)
    spec = SandboxSpec(backend="test")
    await registry.open("box", spec)
    held = await stores.sandboxes.get("box")
    assert held
    if stage == "cache":
        live.id = "other"
    else:
        registry = SandboxRegistry({"test": provider}, stores.sandboxes)
        if stage != "none":
            provider.attach.return_value = (
                None
                if stage == "missing"
                else SimpleNamespace(id="" if stage == "empty" else "other", close=AsyncMock())
            )

    if stage == "none":
        assert await registry.attach("box") is live
    else:
        with pytest.raises(RuntimeError):
            if stage == "open":
                await registry.open("box", spec)
            else:
                await registry.attach("box")
    assert await stores.sandboxes.get("box") == held
    assert provider.open.await_count == 1
    live.close.assert_not_awaited()


@pytest.mark.parametrize("identity", ["", None, " ", 34, "a\nb"])
async def test_an_invalid_allocation_cannot_be_advertised(stores, identity):
    provider = provider_for(SimpleNamespace(id=identity, close=AsyncMock()))
    registry = SandboxRegistry({"test": provider}, stores.sandboxes)
    with pytest.raises(RuntimeError):
        await registry.open("box", SandboxSpec(backend="test"))
    held = await stores.sandboxes.get("box")
    assert not held or held.transition == "unknown"
    assert "box" not in registry._live
