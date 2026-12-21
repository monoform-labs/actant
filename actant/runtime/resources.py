"""A managed sandbox belongs to one run generation until an explicit transfer."""

from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass, replace
from typing import Protocol
from uuid import uuid4

from pydantic import TypeAdapter

from actant.infra.sandbox.base import Sandbox, SandboxSpec
from actant.infra.sandbox.registry import AllocationClaimed, SandboxRegistry
from actant.infra.sandbox.store import SandboxRecord, spec_to_json
from actant.runtime.interfaces.stores import LockedThread, RuntimeStores
from actant.runtime.interfaces.receipts import Due, Receipt
from actant.runtime.notifications import verified_completion
import actant.runtime.temporal.generations as generations
import actant.runtime.stops as stops
from actant.runtime.types.threads import ThreadStatus


@dataclass(frozen=True)
class Owner:
    agent_id: str
    thread_id: str
    run_id: str
    generation: int

    @property
    def id(self) -> str:
        return _OWNER.dump_json(self).decode()

    async def active(self, stores: RuntimeStores) -> bool:
        async with stores.thread_transaction(self.agent_id, self.thread_id) as tx:
            thread = await tx.threads.get(self.agent_id, self.thread_id)
            return (
                thread.status == ThreadStatus.ACTIVE
                and thread.active_run_id == self.run_id
                and thread.sandbox_id is None
                and await owner_for(tx, self.run_id) == self
            )


_OWNER = TypeAdapter(Owner)


async def owner_for(tx: LockedThread, run_id: str) -> Owner | None:
    generation = await generations.generation(tx, run_id)
    if generation is None:
        return None
    return Owner(tx.agent_id, tx.thread_id, run_id, generation.number)


class SandboxUnavailable(RuntimeError):
    """The observed owner cannot safely open or use this resource."""


def _transferable(previous: SandboxRecord, owner: Owner, spec: SandboxSpec) -> None:
    if previous.owner_id is None:
        raise SandboxUnavailable("unowned or application-managed sandbox")
    prior = _OWNER.validate_json(previous.owner_id)
    if (
        prior.agent_id != owner.agent_id
        or prior.thread_id != owner.thread_id
        or prior.generation > owner.generation
        or (prior.generation == owner.generation and prior.run_id != owner.run_id)
        or previous.spec.backend != spec.backend
    ):
        raise SandboxUnavailable("another owner or backend controls this sandbox")


async def acquire(
    stores: RuntimeStores,
    registry: SandboxRegistry,
    owner: Owner,
    spec: SandboxSpec,
) -> Sandbox:
    """A second worker may attach after publication. No provider work holds a store lock."""
    registry.provider(spec.backend)
    delay = 0.01
    deadline = time.monotonic() + spec.restore_timeout_s

    async def active() -> bool:
        return await owner.active(stores)

    async def provision(reserved: SandboxRecord) -> Sandbox | None:
        try:
            ready = await registry.provision(reserved, active)
        except AllocationClaimed:
            return None
        handle = await registry.use(ready)
        if handle is None:
            raise SandboxUnavailable("new allocation already reclaimed")
        if await active():
            return handle
        await registry.retire(ready, handle=handle)
        raise SandboxUnavailable("sandbox run is no longer active")

    while await active():
        if time.monotonic() >= deadline:
            raise SandboxUnavailable("allocation still awaiting reconciliation")
        previous = await stores.sandboxes.get(owner.thread_id)
        if previous is not None:
            _transferable(previous, owner, spec)
            if previous.transition == "opening":
                # No provider request until provision claims this exact reservation.
                if previous.owner_id != owner.id or spec_to_json(previous.spec) != spec_to_json(
                    spec
                ):
                    await stores.sandboxes.forget_if(previous)
                    continue
                if (live := await provision(replace(previous, spec=spec))) is not None:
                    return live
                continue
            if previous.transition == "allocating":
                await asyncio.sleep(delay)
                delay = min(delay * 2, 1)
                continue
            if previous.transition:
                raise SandboxUnavailable(f"sandbox requires reconciliation: {previous.transition}")
            if previous.owner_id != owner.id or spec_to_json(previous.spec) != spec_to_json(spec):
                # Transfer the durable workspace without changing its backend handle.
                replacement = replace(previous, owner_id=owner.id, lease_id=uuid4().hex, spec=spec)
                if not await active():
                    break
                if not await stores.sandboxes.exchange(previous, replacement):
                    continue
                registry.discard(previous)
                previous = replacement
            if not await active():
                await registry.retire(previous)
                break
            live = await registry.use(previous)
            if live is not None:
                if await active():
                    return live
                await registry.retire(previous, handle=live)
                break

        # Empty mapping or a positively reclaimed provider ID. Only one worker
        # can move this reservation from opening to allocating.
        reserved = SandboxRecord(owner.thread_id, "", spec, owner.id, uuid4().hex, "opening")
        if not await active():
            break
        if not await stores.sandboxes.exchange(previous, reserved):
            continue
        if (live := await provision(reserved)) is not None:
            return live
    raise SandboxUnavailable("sandbox run is no longer active")


class CloseHook(Protocol):
    """Older activity hosts can supply a cleanup hook without managing a registry."""

    async def close(self, sandbox_id: str) -> None: ...


async def release(
    stores: RuntimeStores, registry: CloseHook | None, thread_id: str, owner: Owner | None
) -> bool:
    """An in-flight allocation is responsible for returning its own late handle."""
    record = await stores.sandboxes.get(thread_id)
    if record is None:
        if registry is not None and not isinstance(registry, SandboxRegistry):
            await registry.close(thread_id)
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
    external = thread.sandbox_id is not None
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
            return due_by is None
        if due_by is not None and (row.ready_at is None or row.ready_at > due_by):
            return False
        if row.state not in ("pending", "releasing"):
            return False
        owner = Owner(agent, thread_id, run_id, subject.number)
        if registry is not None and not isinstance(registry, SandboxRegistry):
            thread = await tx.threads.get(agent, thread_id)
            if thread.active_run_id or await generations.latest_run_id(tx, thread) != run_id:
                return False
        claim = replace(row, state="releasing", ready_at=time.time() + RETRY_AFTER)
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
