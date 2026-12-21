"""Compare application allocation attempts before dispatching any provider work."""

from __future__ import annotations

import asyncio
from dataclasses import replace
from uuid import uuid4, uuid5, NAMESPACE_URL

from actant.infra.sandbox.base import SandboxSpec
from actant.infra.sandbox.store import SandboxRecord, SandboxStore


def reserve(sandbox_id: str, spec: SandboxSpec, previous: SandboxRecord | None) -> SandboxRecord:
    # Two observers of a reclaim can join that exact replacement. Never follow
    # an unrelated close and reopen just because the name is still in use.
    lease = (
        uuid5(NAMESPACE_URL, "actant:sandbox:reclaim:" + previous.lease_id).hex
        if previous and previous.lease_id
        else uuid4().hex
    )
    return SandboxRecord(sandbox_id, "", spec, lease_id=lease, transition="allocating")


async def competing(
    store: SandboxStore,
    previous: SandboxRecord | None,
    claim: SandboxRecord,
) -> SandboxRecord:
    current = await store.get(claim.sandbox_id)
    if current is None or (previous is not None and current.same_lease(previous)):
        raise RuntimeError("sandbox reservation was rejected")
    if previous is not None and current.lease_id != claim.lease_id:
        raise RuntimeError("sandbox changed while reopening")
    return current


async def ready(store: SandboxStore, claim: SandboxRecord) -> SandboxRecord:
    """Join one application allocation. A timeout never permits a second open."""
    if claim.owner_id is not None:
        raise RuntimeError("sandbox is reserved by a managed run")
    if claim.transition is None:
        return claim
    if claim.transition != "allocating" or not claim.lease_id or claim.provider_id:
        raise RuntimeError("sandbox is reserved pending recovery")

    delay = 0.025
    async with asyncio.timeout(claim.spec.restore_timeout_s):
        while True:
            current = await store.get(claim.sandbox_id)
            if current is None:
                break
            if current.same_lease(claim):
                await asyncio.sleep(delay)
                delay = min(2 * delay, 1)
                continue
            if current.provider_id and current.same_lease(
                replace(claim, provider_id=current.provider_id, transition=None)
            ):
                return current
            break
    raise RuntimeError("sandbox allocation changed while waiting")


def abandoned(claim: SandboxRecord) -> SandboxRecord:
    return replace(claim, transition="abandon")


async def check_dispatch(store: SandboxStore, claim: SandboxRecord) -> None:
    """A close may have won before the reservation's commit reply."""
    current = await store.get(claim.sandbox_id)
    if current and current.same_lease(claim):
        return
    if current and current.same_lease(abandoned(claim)):
        await store.forget_if(current)  # no request reached the provider
    raise RuntimeError("sandbox closed before allocation")


async def request_close(store: SandboxStore, claim: SandboxRecord) -> SandboxRecord | None:
    """Persist a close intent, or hand the exact winning publication to retirement."""
    if await store.exchange(claim, abandoned(claim)):
        return None
    current = await store.get(claim.sandbox_id)
    if current is None:
        return None
    if current.same_lease(claim):
        raise RuntimeError("store rejected the sandbox close request")
    if current.provider_id and current.same_lease(
        replace(claim, provider_id=current.provider_id, transition=None)
    ):
        return current
    return None


async def upgrade(store: SandboxStore, legacy: SandboxRecord) -> SandboxRecord:
    """Assign a pre-lease application row a durable identity before any provider call."""
    if legacy.owner_id is not None or legacy.transition is not None or not legacy.provider_id:
        raise RuntimeError("expected an open application workspace")
    if legacy.lease_id is not None:
        if not legacy.lease_id.strip():
            raise RuntimeError("invalid application lease")
        return legacy
    stamped = replace(legacy, lease_id="legacy-" + uuid4().hex)
    try:
        if await store.exchange(legacy, stamped):
            return stamped
    except Exception:
        # A committed upgrade can be recognized without another provider operation.
        if (found := await store.get(legacy.sandbox_id)) and found.same_lease(stamped):
            return stamped
        raise
    current = await store.get(legacy.sandbox_id)
    if (
        current
        and current.lease_id
        and current.lease_id.startswith("legacy-")
        and replace(current, lease_id=None).same_lease(legacy)
    ):
        return current
    raise RuntimeError("cannot verify the upgraded application workspace")
