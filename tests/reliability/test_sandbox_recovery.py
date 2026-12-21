"""Hard crashes require final evidence, even if the old worker has disappeared."""

from dataclasses import replace

import pytest
from worker_fixtures import context

from actant.infra.sandbox.base import SandboxSpec
from actant.infra.sandbox.store import SandboxRecord
from actant.runtime import reconcile_sandbox_absence, resources
from actant.runtime.cancellation import record_cancelled
from actant.runtime.temporal.activities.runs import RunActivities
from actant.runtime.temporal.types import StartRunInput


@pytest.mark.parametrize("phase", ["allocating", "unknown", "closing"])
@pytest.mark.parametrize("committed", [False, True])
async def test_evidence_for_one_held_lease_survives_lost_reply(
    stores, monkeypatch, phase, committed
):
    runs = RunActivities(context(stores))
    await runs.start_run(StartRunInput("a", "t", "old", 4))
    owner = resources.Owner("a", "t", "old", 1)
    remote = "provider" if phase == "closing" else ""
    held = SandboxRecord("t", remote, SandboxSpec(), owner.id, "lease", phase)
    assert await stores.sandboxes.exchange(None, held)

    async def confirm(lease="lease", evidence="provider/log/7"):
        return await reconcile_sandbox_absence(
            stores,
            "a",
            "t",
            "old",
            lease_id=lease,
            transition=phase,
            provider_id=remote,
            evidence=evidence,
        )

    with pytest.raises(ValueError, match="closed run"):
        await confirm()
    assert await record_cancelled(stores, "a", "t")
    with pytest.raises(ValueError, match="evidence"):
        await confirm(evidence=" ")
    assert not await confirm("unrelated")
    assert not await resources.release(stores, None, "t", owner)
    forget = stores.sandboxes.forget_if

    async def lost(record):
        if committed:
            await forget(record)
        raise TimeoutError

    monkeypatch.setattr(stores.sandboxes, "forget_if", lost)
    with pytest.raises(TimeoutError):
        await confirm()
    monkeypatch.setattr(stores.sandboxes, "forget_if", forget)
    assert await confirm()
    assert await stores.sandboxes.get("t") is None
    with pytest.raises(ValueError, match="immutable"):
        await confirm(evidence="different")
    await runs.start_run(StartRunInput("a", "t", "new", 4))
    successor = replace(held, owner_id=resources.Owner("a", "t", "new", 2).id, lease_id="new")
    assert await stores.sandboxes.exchange(None, successor)
    assert await confirm()
    assert not await confirm(lease="new")
    assert await stores.sandboxes.get("t") == successor


@pytest.mark.parametrize("old_generation", [False, True])
async def test_restart_before_provider_claim_has_one_opener(stores, old_generation):
    import asyncio
    from types import SimpleNamespace
    from unittest.mock import AsyncMock, create_autospec
    from actant.infra.sandbox.base import SandboxProvider
    from actant.infra.sandbox.registry import SandboxRegistry
    from actant.runtime.temporal.types import FinalizeRunInput

    runs = RunActivities(context(stores))
    await runs.start_run(StartRunInput("a", "t", "old", 4))
    owner = resources.Owner("a", "t", "old", 1)
    spec = SandboxSpec(backend="test")
    abandoned = SandboxRecord("t", "", spec, owner.id, "lease", "opening")
    assert await stores.sandboxes.exchange(None, abandoned)
    if old_generation:
        await runs.finalize_run(FinalizeRunInput("a", "t", "old", "completed", 0))
        await runs.start_run(StartRunInput("a", "t", "new", 4))
        owner = resources.Owner("a", "t", "new", 2)
    provider = create_autospec(SandboxProvider, instance=True)
    live = SimpleNamespace(id="fresh", close=AsyncMock())
    provider.open.return_value = provider.attach.return_value = live
    registries = [SandboxRegistry({"test": provider}, stores.sandboxes) for _ in range(4)]
    async with asyncio.timeout(5):
        handles = await asyncio.gather(
            *(resources.acquire(stores, reg, owner, spec) for reg in registries)
        )
    assert all(handle is live for handle in handles)
    record = await stores.sandboxes.get("t")
    assert record and record.provider_id == "fresh" and record.owner_id == owner.id
    assert (record.lease_id == "lease") == (not old_generation)
    assert not record.transition
    provider.open.assert_awaited_once()
    live.close.assert_not_awaited()
