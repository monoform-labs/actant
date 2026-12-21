"""A managed sandbox belongs to one run generation until an explicit transfer."""

from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass, replace
from typing import Protocol
from uuid import uuid4

from pydantic import StrictInt, TypeAdapter

from actant.infra.sandbox.access import SandboxAccess
from actant.infra.sandbox.base import Sandbox, SandboxSpec
from actant.infra.sandbox.registry import (
    AllocationClaimed,
    SandboxRegistry,
    SandboxBinding,
    BoundSandbox,
)
from actant.infra.sandbox.store import SandboxRecord, snapshot, spec_key
import actant.runtime.effects as effects
import actant.runtime.name_cleanup as name_cleanup
from actant.runtime.interfaces.stores import LockedThread, RuntimeStores
from actant.runtime.interfaces.receipts import Due, Receipt
from actant.runtime.notifications import verified_completion
import actant.runtime.temporal.generations as generations
import actant.runtime.stops as stops
from actant.runtime.temporal.ownership import worker_owns_run
from actant.runtime.types.threads import RunStatus, ThreadStatus


async def eligible(
    tx: LockedThread, run_id: str, sandbox_id: str | None, access: SandboxAccess | None
) -> bool:
    """The request, run and worker must all still own the same sandbox grant."""
    try:
        thread = await tx.threads.get(tx.agent_id, tx.thread_id)
        run = await tx.runs.get(run_id)
    except KeyError:
        return False
    return (
        thread.status == ThreadStatus.ACTIVE
        and thread.active_run_id == run_id
        and (thread.sandbox_id, thread.sandbox_access) == (sandbox_id, access)
        and (run.agent_id, run.thread_id, run.id) == (tx.agent_id, tx.thread_id, run_id)
        and run.status == RunStatus.ACTIVE
        and await worker_owns_run(tx, run_id, sandbox_for=thread)
        and await tx.receipts.get("closing", run_id) is None
        and await tx.receipts.get("retirement", run_id) is None
    )


@dataclass(frozen=True)
class Owner:
    agent_id: str
    thread_id: str
    run_id: str
    generation: StrictInt

    @property
    def id(self) -> str:
        return _OWNER.dump_json(self).decode()

    async def active(self, stores: RuntimeStores, access: SandboxAccess | None = None) -> bool:
        async with stores.thread_transaction(self.agent_id, self.thread_id) as tx:
            return await owner_for(tx, self.run_id) == self and await eligible(
                tx, self.run_id, None, access
            )


_OWNER = TypeAdapter(Owner)


async def owner_for(tx: LockedThread, run_id: str) -> Owner | None:
    generation = await generations.generation(tx, run_id)
    if generation is None:
        return None
    return Owner(tx.agent_id, tx.thread_id, run_id, generation.number)


class SandboxUnavailable(RuntimeError):
    """The observed owner cannot safely open or use this resource."""


async def _transferable(
    stores: RuntimeStores,
    previous: SandboxRecord,
    owner: Owner,
    spec: SandboxSpec,
    access: SandboxAccess | None,
) -> None:
    if previous.owner_id is None:
        raise SandboxUnavailable("unowned or application-managed sandbox")
    # An attached backend still runs with the configuration used at launch.
    if spec_key(previous.spec) != spec_key(spec):
        raise SandboxUnavailable("retire the managed sandbox before changing its specification")
    try:
        prior = _OWNER.validate_json(previous.owner_id)
    except ValueError:
        raise SandboxUnavailable("invalid sandbox owner") from None
    if (
        not previous.lease_id
        or previous.sandbox_id != owner.thread_id
        or prior.id != previous.owner_id
        or prior.generation < 1
        or prior.agent_id != owner.agent_id
        or prior.thread_id != owner.thread_id
        or prior.generation > owner.generation
        or (prior.generation == owner.generation and prior.run_id != owner.run_id)
    ):
        raise SandboxUnavailable("another owner controls this sandbox")
    if prior == owner:
        return
    # A smaller number alone does not prove that the previous worker has
    # stopped writing. Cancellation requires retirement, never inheritance.
    async with stores.thread_transaction(owner.agent_id, owner.thread_id) as tx:
        original = await generations.generation(tx, prior.run_id)
        completion = await tx.receipts.get("completion", prior.run_id)
        if (
            not original
            or original.run_id != prior.run_id
            or original.number != prior.generation
            or (original.sandbox and original.sandbox != generations.SandboxGrant(None, access))
            or not completion
            or not (event := verified_completion(tx, completion, original))
            or event.outcome == "cancelled"
            or await tx.receipts.get("retirement", prior.run_id)
            or await effects.open_attempts(tx, prior.run_id)
            or await effects.unresolved(tx, prior.run_id)
        ):
            raise SandboxUnavailable("the previous sandbox owner has not settled")


async def acquire(
    stores: RuntimeStores,
    registry: SandboxRegistry,
    owner: Owner,
    spec: SandboxSpec,
    *,
    access: SandboxAccess | None = None,
) -> Sandbox:
    return (await acquire_bound(stores, registry, owner, spec, access=access)).handle


async def acquire_bound(
    stores: RuntimeStores,
    registry: SandboxRegistry,
    owner: Owner,
    spec: SandboxSpec,
    *,
    access: SandboxAccess | None = None,
) -> BoundSandbox:
    """A second worker may attach after publication. No provider work holds a store lock."""
    spec = snapshot(spec)
    registry.provider(spec.backend)
    delay = 0.01
    deadline = time.monotonic() + spec.restore_timeout_s

    async def active() -> bool:
        return await owner.active(stores, access)

    async def require_change(previous: SandboxRecord | None) -> None:
        current = await stores.sandboxes.get(owner.thread_id)
        if current is previous or (current and previous and current.same_lease(previous)):
            # Retrying this exact comparison can spin until the restore deadline.
            raise SandboxUnavailable("store rejected an unchanged sandbox lease")

    async def provision(reserved: SandboxRecord) -> BoundSandbox | None:
        try:
            ready = await registry.provision(reserved, active)
        except AllocationClaimed:
            await require_change(reserved)
            return None
        handle = await registry.use(ready)
        if handle is None:
            raise SandboxUnavailable("new allocation already reclaimed")
        if await active():
            return BoundSandbox(handle, SandboxBinding.of(ready))
        await registry.retire(ready, handle=handle)
        raise SandboxUnavailable("sandbox run is no longer active")

    while await active():
        if time.monotonic() >= deadline:
            raise SandboxUnavailable("allocation still awaiting reconciliation")
        previous = await stores.sandboxes.get(owner.thread_id)
        if previous is not None:
            await _transferable(stores, previous, owner, spec, access)
            if previous.transition == "opening":
                # No provider request until provision claims this exact reservation.
                if previous.owner_id != owner.id:
                    if not await stores.sandboxes.forget_if(previous):
                        await require_change(previous)
                    continue
                if (fresh := await provision(replace(previous, spec=spec))) is not None:
                    return fresh
                continue
            if previous.transition == "allocating":
                await asyncio.sleep(delay)
                delay = min(delay * 2, 1)
                continue
            if previous.transition:
                raise SandboxUnavailable(f"sandbox requires reconciliation: {previous.transition}")
            if previous.owner_id != owner.id:
                # Transfer the durable workspace without changing its backend handle.
                replacement = replace(previous, owner_id=owner.id, lease_id=uuid4().hex)
                if not await active():
                    break
                if not await stores.sandboxes.exchange(previous, replacement):
                    await require_change(previous)
                    continue
                registry.discard(previous)
                previous = replacement
            if not await active():
                await registry.retire(previous)
                break
            live = await registry.use(previous)
            if live is not None:
                if await active():
                    return BoundSandbox(live, SandboxBinding.of(previous))
                await registry.retire(previous, handle=live)
                break

        # Empty mapping or a positively reclaimed provider ID. Only one worker
        # can move this reservation from opening to allocating.
        reserved = SandboxRecord(owner.thread_id, "", spec, owner.id, uuid4().hex, "opening")
        if not await active():
            break
        if not await stores.sandboxes.exchange(previous, reserved):
            await require_change(previous)
            continue
        if (fresh := await provision(reserved)) is not None:
            return fresh
    raise SandboxUnavailable("sandbox run is no longer active")


class CloseHook(Protocol):
    """Older activity hosts can supply a cleanup hook without managing a registry."""

    async def close(self, sandbox_id: str) -> None: ...


async def release(
    stores: RuntimeStores,
    registry: CloseHook | None,
    thread_id: str,
    owner: Owner | None,
    *,
    legacy: tuple[str, str | None] | None = None,
) -> bool:
    """An in-flight allocation is responsible for returning its own late handle."""
    record = await stores.sandboxes.get(thread_id)
    if record is None:
        if registry is not None and not isinstance(registry, SandboxRegistry):
            if owner is not None and owner.thread_id != thread_id:
                return False
            subject = (owner.agent_id, owner.run_id) if owner else legacy
            if not subject:
                return False
            return await name_cleanup.invoke(
                stores, subject[0], thread_id, subject[1], "workspace", registry.close
            )
        return True
    if owner is None or owner.thread_id != thread_id:
        return False
    if record.owner_id != owner.id:
        # Never infer ownership from an unversioned mapping or a shared name.
        return record.owner_id is not None
    if record.transition == "opening":
        return await stores.sandboxes.forget_if(record)
    if not isinstance(registry, SandboxRegistry) or record.transition in (
        "opening",
        "allocating",
        "unknown",
        "closing",
    ):
        return False
    if await registry.retire(record):
        return True
    current = await stores.sandboxes.get(owner.thread_id)
    return current is None or current.owner_id != owner.id


RETRY_AFTER = 30.0


def _witness(owner: generations.Generation) -> Receipt:
    return Receipt(
        "worker_cleanup",
        owner.run_id,
        {"workflow": owner.workflow_id, "execution": owner.execution_id},
        position=owner.number,
        scope=owner.scope,
    )


async def reached_cleanup(tx: LockedThread, run_id: str) -> bool:
    """Record worker cleanup or proven closure and check for an earlier provider release."""
    owner = await generations.generation(tx, run_id)
    if owner is None or owner.run_id != run_id:
        return False
    await tx.receipts.put(_witness(owner))
    return _released(await tx.receipts.get("retirement", run_id), owner)


def _released(row: Receipt | None, owner: generations.Generation) -> bool:
    return (
        row is not None
        and row.key == owner.run_id
        and row.state in ("released", "external")
        and (
            owner.sandbox is None
            or (row.state == "external") == (owner.sandbox.sandbox_id is not None)
        )
        and (row.scope, row.position) == (owner.scope, owner.number)
    )


async def cleanup_complete(tx: LockedThread, run_id: str) -> bool:
    """A separate stop may have closed this child before its parent found it."""
    owner = await generations.generation(tx, run_id)
    event = await tx.receipts.get("completion", run_id)
    if owner is None or event is None or owner != await generations.current(tx):
        return False
    terminal = verified_completion(tx, event, owner)
    if terminal is None:
        return False
    retirement = await tx.receipts.get("retirement", run_id)
    if retirement is None:
        # A withdrawal may change thread status without cancelling the
        # earlier run. Only an actual cancellation creates a retirement.
        return terminal.outcome != "cancelled"
    return _released(retirement, owner) and await tx.receipts.get(
        "worker_cleanup", run_id
    ) == _witness(owner)


async def request_release(tx: LockedThread, run_id: str) -> None:
    """Persist the retirement obligation with cancellation, including before a crash."""
    owner = await generations.generation(tx, run_id)
    if owner is None or await tx.receipts.get("retirement", run_id):
        return
    thread = await tx.threads.get(tx.agent_id, tx.thread_id)
    grant = owner.sandbox or generations.SandboxGrant.of(thread)
    external = grant.sandbox_id is not None
    await tx.receipts.put(
        Receipt(
            "retirement",
            run_id,
            {},
            state="external" if external else "pending",
            scope=owner.scope,
            position=owner.number,
            ready_at=None if external else time.time() + RETRY_AFTER,
        )
    )


async def retire(
    stores: RuntimeStores,
    registry: CloseHook | None,
    target: Due,
    *,
    scope: str | None = None,
    due_by: float | None = None,
) -> bool:
    """Retry the recorded provider release, independently of the lifetime of a workflow."""
    agent, thread_id, run_id = target.agent_id, target.thread_id, target.key
    async with stores.thread_transaction(agent, thread_id) as tx:
        row = await tx.receipts.get("retirement", run_id)
        if row is None or (scope is not None and row.scope != scope):
            return False
        subject = await generations.generation(tx, run_id)
        if not subject or (subject.run_id, subject.number, subject.scope) != (
            run_id,
            row.position,
            row.scope,
        ):
            return False
        if row.state in ("released", "external"):
            return due_by is None and _released(row, subject)
        if subject.sandbox and subject.sandbox.sandbox_id is not None:
            return False
        if due_by is not None and (row.ready_at is None or row.ready_at > due_by):
            return False
        if row.state not in ("pending", "releasing"):
            return False
        owner = Owner(agent, thread_id, run_id, subject.number)
        hook = registry is not None and not isinstance(registry, SandboxRegistry)
        seen = await name_cleanup.workspace_state(tx, run_id)
        if seen not in (None, "done") or (row.data.get("hook") and not hook and seen != "done"):
            return False
        if hook:
            thread = await tx.threads.get(agent, thread_id)
            if thread.active_run_id or await generations.latest_run_id(tx, thread) != run_id:
                return False
        claim = replace(
            row,
            data={**row.data, "hook": True} if hook else row.data,
            state="releasing",
            ready_at=time.time() + RETRY_AFTER,
        )
        if row.state == claim.state and (row.ready_at or 0) > time.time():
            return False
        await tx.receipts.put(claim)

    released = await release(stores, registry, thread_id, owner)
    async with stores.thread_transaction(agent, thread_id) as tx:
        current = await tx.receipts.get("retirement", run_id)
        if subject != await generations.generation(tx, run_id):
            return False
        if current is None or current != claim:
            return bool(current and current.state == "released")
        await tx.receipts.put(
            replace(
                current,
                state="released" if released else "pending",
                ready_at=None if released else time.time() + RETRY_AFTER,
            )
        )
        if released and await tx.receipts.get("worker_cleanup", run_id) == _witness(subject):
            # Recovery can finish on a fresh process after a successor has started.
            # Provider release alone cannot attest that the worker stopped.
            await stops.acknowledge(tx, run_id, cleanup=True)
    return released


async def confirm_hook(tx: LockedThread, run_id: str) -> None:
    """Only the exact proven hook can settle a managed retirement."""
    owner = await generations.generation(tx, run_id)
    if owner is None:
        return
    row = await tx.receipts.get("retirement", run_id)
    if (
        not row
        or row.data.get("hook") is not True
        or row.state not in ("pending", "releasing", "released")
    ):
        raise ValueError("unrecognized callback retirement")
    released = replace(row, state="released", ready_at=None)
    if owner.run_id != run_id or not _released(released, owner):
        raise ValueError("cleanup belongs to another generation")
    await tx.receipts.put(released)
    if await tx.receipts.get("worker_cleanup", run_id) == _witness(owner):
        await stops.acknowledge(tx, run_id, cleanup=True)
