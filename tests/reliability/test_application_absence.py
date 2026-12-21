"""Application allocations have no run to carry their absence decision."""

from dataclasses import replace
from unittest.mock import AsyncMock

import pytest

from actant.infra.sandbox.base import SandboxSpec
from actant.infra.sandbox.store import SandboxRecord
from actant.runtime import reconcile_application_sandbox_absence


@pytest.mark.parametrize("transition", ["allocating", "abandon", "unknown", "closing", "release"])
@pytest.mark.parametrize("committed", [True, False])
async def test_exact_absence_decision_survives_process_loss(
    stores, monkeypatch, transition, committed
):
    store = stores.sandboxes
    provider_id = "known" if transition in ("closing", "release") else ""
    held = SandboxRecord(
        "shared", provider_id, SandboxSpec(), lease_id="held", transition=transition
    )
    assert await store.exchange(None, held)

    async def resolve(record=held, proof="audit/1"):
        return await reconcile_application_sandbox_absence(stores, record, evidence=proof)

    assert not await resolve(replace(held, spec=SandboxSpec(network=True)))
    assert not await resolve(replace(held, lease_id="other"))
    with pytest.raises(ValueError):
        await resolve(proof="\n")
    forget = store.forget_if

    async def interrupt(record):
        if committed:
            assert await forget(record)
        raise TimeoutError()

    with monkeypatch.context() as m:
        m.setattr(store, "forget_if", interrupt)
        with pytest.raises(TimeoutError):
            await resolve()

    with pytest.raises(ValueError, match="immutable"):
        await resolve(proof="audit/2")
    assert await resolve()
    assert await store.get("shared") is None
    successor = replace(held, lease_id="successor", transition=None, provider_id="live")
    assert await store.exchange(None, successor)
    assert await resolve()
    assert await store.get("shared") == successor


@pytest.mark.parametrize(
    "change",
    [
        {"owner_id": "managed"},
        {"transition": "legacy_close"},
        {"transition": None, "provider_id": "live"},
        {"transition": "closing"},
        {"transition": "unknown", "provider_id": "live"},
        {"lease_id": None},
    ],
)
async def test_operator_cannot_retire_a_different_resource(stores, monkeypatch, change):
    record = replace(
        SandboxRecord("shared", "", SandboxSpec(), lease_id="lease", transition="allocating"),
        **change,
    )
    forget = AsyncMock()
    monkeypatch.setattr(stores.sandboxes, "forget_if", forget)
    with pytest.raises(ValueError):
        await reconcile_application_sandbox_absence(stores, record, evidence="proof")
    forget.assert_not_awaited()
