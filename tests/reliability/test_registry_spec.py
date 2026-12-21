"""A reused name does not mean two deployments own the same workspace."""

from types import SimpleNamespace
from dataclasses import replace
from unittest.mock import AsyncMock

import pytest
from test_registry_identity import provider_for
from actant.infra.sandbox.base import SandboxSpec
from actant.infra.sandbox.registry import SandboxRegistry


@pytest.mark.parametrize("cold", [True, False])
@pytest.mark.parametrize(
    "change",
    [
        {"backend": "other"},
        {"env": {"X": "different"}},
        {"network": True},
        {"mount": "other"},
        {"services": {"y": "other:name"}},
        {"secrets": ("other",)},
        {"cpu": True},
        {"push_exclude": ("logs",)},
        {},
    ],
)
async def test_application_owner_cannot_relabel_a_live_workspace(stores, cold, change):
    spec = SandboxSpec(backend="test", cpu=1)
    handle = SimpleNamespace(id="allocated", close=AsyncMock())
    primary = provider_for(handle)
    other = provider_for(SimpleNamespace(id="allocated", close=AsyncMock()))
    providers = {"test": primary, "other": other}
    registry = SandboxRegistry(providers, stores.sandboxes)
    assert await registry.open("box", spec) is handle
    original = await stores.sandboxes.get("box")
    if cold:
        registry = SandboxRegistry(providers, stores.sandboxes)
    if change:
        with pytest.raises(RuntimeError, match="specification"):
            await registry.open("box", replace(spec, **change))
        primary.attach.assert_not_awaited()
    else:
        assert await registry.open("box", spec) is handle
    assert await stores.sandboxes.get("box") == original
    assert primary.open.await_count == 1
    other.attach.assert_not_awaited()
    other.open.assert_not_awaited()
    handle.close.assert_not_awaited()
