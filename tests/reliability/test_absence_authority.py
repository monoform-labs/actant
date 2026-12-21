"""A completion for another subject cannot release a managed allocation."""

from dataclasses import replace

import pytest
from worker_fixtures import context

from actant.infra.sandbox.base import SandboxSpec
from actant.infra.sandbox.store import SandboxRecord
from actant.runtime import reconcile_sandbox_absence, resources
from actant.runtime.cancellation import record_cancelled
from actant.runtime.temporal.activities.runs import RunActivities
from actant.runtime.temporal.types import StartRunInput


@pytest.mark.parametrize(
    "error", ["event", "scope", "number", "external", "owner", "spec", "none"]
)
async def test_verified_terminal_owner_before_releasing_a_held_lease(stores, error, monkeypatch):
    await RunActivities(context(stores)).start_run(
        StartRunInput("a", "t", "run", 3, sandbox_id="external" if error == "external" else None)
    )
    held = SandboxRecord(
        "t", "", SandboxSpec(), resources.Owner("a", "t", "run", 1).id, "lease", "unknown"
    )
    assert await stores.sandboxes.exchange(None, held)
    assert await record_cancelled(stores, "a", "t")

    async def confirm():
        return await reconcile_sandbox_absence(
            stores,
            "a",
            "t",
            "run",
            lease_id="lease",
            transition="unknown",
            provider_id="",
            evidence="incident/01",
        )

    async with stores.thread_transaction("a", "t") as tx:
        done = await tx.receipts.get("completion", "run")
        assert done
        if error == "event":
            await tx.receipts.put(
                replace(done, data={"event": {**done.data["event"], "agent_id": "other"}})
            )
        if error == "scope":
            await tx.receipts.put(replace(done, scope="other"))
        if error == "number":
            await tx.receipts.put(replace(done, position=2))
        if error == "owner":
            subject = await tx.receipts.get("generation", "run")
            assert subject
            await tx.receipts.put(replace(subject, data={**subject.data, "run_id": "other"}))
    if error == "spec":

        async def lost(record):
            raise TimeoutError()

        with monkeypatch.context() as m:
            m.setattr(stores.sandboxes, "forget_if", lost)
            with pytest.raises(TimeoutError):
                await confirm()
        changed = replace(held, spec=SandboxSpec(network=True))
        assert await stores.sandboxes.exchange(held, changed)
        held = changed

    if error == "none":
        assert await confirm()
        assert await stores.sandboxes.get("t") is None
    else:
        with pytest.raises(ValueError):
            await confirm()
        assert await stores.sandboxes.get("t") == held
        async with stores.thread_transaction("a", "t") as tx:
            assert bool(await tx.receipts.get("sandbox_absent", "lease")) == (error == "spec")
