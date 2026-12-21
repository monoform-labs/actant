"""A reader must not act on a deployment whose settings it cannot preserve."""

from unittest.mock import create_autospec
from types import SimpleNamespace
from dataclasses import replace
import pytest

from actant.infra.sandbox.base import SandboxProvider, SandboxSpec
from actant.infra.sandbox.registry import SandboxRegistry
from actant.infra.sandbox.postgres import ActantSandboxModel, SQLAlchemySandboxStore
from actant.infra.sandbox.store import SandboxRecord, spec_from_json, stored_spec


@pytest.mark.parametrize(
    "extra",
    [
        {"future": True},
        {"services": {"s": {"path": "x:y", "future": True}}},
        {"services": {"s": {"path": "x:y", "processes": True}}},
    ],
)
async def test_unknown_or_lossy_stored_spec_blocks_access_and_old_writers(stores, extra):
    store = stores.sandboxes
    raw = {"backend": "test", **extra}
    decoded = spec_from_json(raw)
    with pytest.raises(ValueError, match="unsupported"):
        stored_spec(raw)
    assert stored_spec({"backend": "test", "services": {"s": {"path": "x:y"}}}).backend == "test"
    if not isinstance(store, SQLAlchemySandboxStore):
        # The memory store never receives wire rows. The import reader remains tolerant.
        assert decoded.backend == "test"
        return

    async with store.session_factory.begin() as session:
        session.add(ActantSandboxModel(sandbox_id="box", provider_id="p", spec=raw))
    provider = create_autospec(SandboxProvider, instance=True)
    provider.attach.return_value = SimpleNamespace(id="p")
    registry = SandboxRegistry({"test": provider}, store)
    stale = SandboxRecord("box", "p", decoded)

    with pytest.raises(ValueError, match="unsupported"):
        await registry.attach("box")
    provider.attach.assert_not_awaited()
    provider.open.assert_not_awaited()
    assert not await store.exchange(stale, replace(stale, lease_id="new"))
    assert not await store.forget_if(stale)
    with pytest.raises(ValueError, match="unsupported"):
        await store.claim("box", expected="p", provider_id="next", spec=SandboxSpec())
    with pytest.raises(ValueError, match="unsupported"):
        await store.forget("box")
    async with store.session_factory() as session:
        row = await session.get(ActantSandboxModel, "box")
        assert row and row.spec == raw and row.provider_id == "p"
