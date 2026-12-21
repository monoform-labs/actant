"""Sandboxes by id: an opaque string their owner picks (a scan's id, a thread's id).

The owner opens the sandbox (:meth:`SandboxRegistry.open`) and closes it
(:meth:`~SandboxRegistry.close`); anything else that works in it attaches by its id
(:meth:`~SandboxRegistry.attach`) and never closes it. The backend's live id
(``provider_id``) and the spec it was opened with are recorded in a
:class:`~actant.infra.sandbox.store.SandboxStore`, so every worker reaches the same sandbox, and
one its backend reclaimed is reopened from that spec.

Process-scoped: a live handle is cached here per sandbox id. This module is part of the
sandbox layer, which the agent runtime depends on and never the reverse: a thread names the
id of the sandbox it runs in, and this module knows nothing of threads.
"""

from __future__ import annotations

import asyncio
from hashlib import sha256
import json
import logging
import time
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass, replace
from typing import Any, NamedTuple, Protocol, runtime_checkable, TypeVar
from uuid import uuid4

from actant.infra.sandbox import allocations
from actant.infra.sandbox.base import Sandbox, SandboxProvider, SandboxSpec
from actant.infra.sandbox.store import SandboxRecord, SandboxStore, snapshot, spec_key

# How long a verified handle is served without asking the backend again. A
# backend reclaims a sandbox after minutes idle, so one verified seconds ago
# was not reclaimed for idleness; attaching on every call instead put a Modal
# poll in front of every tool call.
VERIFIED_FOR_S = 5.0
logger = logging.getLogger(__name__)
#: How long ``close`` waits for a cancelled in-flight resolve to clean up.
CANCEL_WAIT_S = 60.0
_T = TypeVar("_T")


def _require_spec(record: SandboxRecord, wanted: str | None) -> None:
    if wanted is not None and spec_key(record.spec) != wanted:
        raise RuntimeError("close the workspace before changing its specification")


def _available(handle: Sandbox) -> bool:
    check = getattr(type(handle), "cache_valid", None)
    return check is None or check(handle) is True


def _provider_id(handle: Sandbox, expected: str | None = None) -> str:
    provider_id = getattr(handle, "id", None)
    if (
        not isinstance(provider_id, str)
        or not provider_id.strip()
        or not provider_id.isprintable()
    ):
        raise RuntimeError("provider did not return a valid allocation ID")
    if expected is not None and provider_id != expected:
        raise RuntimeError("provider returned another sandbox")
    return provider_id


@dataclass
class _Verified:
    sandbox: Sandbox
    at: float
    record: SandboxRecord


@dataclass(frozen=True)
class SandboxBinding:
    """Opaque identity of one ready allocation. Safe to retain across a slow tool build."""

    sandbox_id: str
    provider_id: str
    key: str

    @classmethod
    def of(cls, record: SandboxRecord) -> SandboxBinding:
        if record.transition is not None or not record.provider_id or not record.lease_id:
            raise RuntimeError("sandbox is not ready")
        data = json.dumps(
            [
                record.sandbox_id,
                record.provider_id,
                record.owner_id,
                record.lease_id,
                spec_key(record.spec),
            ]
        ).encode()
        return cls(record.sandbox_id, record.provider_id, sha256(data).hexdigest())


class BoundSandbox(NamedTuple):
    """The handle and the exact allocation observed by this borrower."""

    handle: Sandbox
    binding: SandboxBinding


@runtime_checkable
class _TaggedProvider(Protocol):
    async def open_for_lease(
        self, spec: SandboxSpec, *, sandbox_id: str, lease_id: str
    ) -> Sandbox: ...


@runtime_checkable
class _ValidatingProvider(Protocol):
    def validate_workspace(self, spec: SandboxSpec, *, sandbox_id: str) -> None: ...


def _validate(provider: SandboxProvider, spec: SandboxSpec, key: str) -> None:
    if isinstance(provider, _ValidatingProvider):
        provider.validate_workspace(snapshot(spec), sandbox_id=key)


@runtime_checkable
class _ScopedProvider(Protocol):
    async def attach_for_sandbox(
        self, spec: SandboxSpec, provider_id: str, *, sandbox_id: str
    ) -> Sandbox: ...


async def _attach(provider: SandboxProvider, record: SandboxRecord) -> Sandbox:
    spec = snapshot(record.spec)
    if isinstance(provider, _ScopedProvider):
        return await provider.attach_for_sandbox(
            spec, record.provider_id, sandbox_id=record.sandbox_id
        )
    return await provider.attach(spec, record.provider_id)


class AllocationClaimed(RuntimeError):
    """A competing worker claimed the opening lease before we called the provider."""


class SandboxRegistry:
    def __init__(self, providers: Mapping[str, SandboxProvider], store: SandboxStore) -> None:
        self._providers = dict(providers)
        self._store = store
        self._live: dict[str, _Verified] = {}
        # One resolve per sandbox and spec at a time, shared by every caller waiting on it.
        self._resolving: dict[tuple[str, str | None], asyncio.Task[BoundSandbox]] = {}

        self._settling: set[asyncio.Future[Any]] = set()

    def provider(self, backend: str) -> SandboxProvider:
        try:
            return self._providers[backend]
        except KeyError:
            raise KeyError(
                f"no sandbox provider registered for backend {backend!r}; "
                f"known: {sorted(self._providers)}"
            ) from None

    async def open(self, sandbox_id: str, spec: SandboxSpec) -> Sandbox:
        """The sandbox, for its owner: the live one kept, else one opened with ``spec``.

        Retries reuse the same specification. A deployment change requires
        draining borrowers and closing the old allocation first. Providers
        supply the opaque image, which cannot be compared across processes.
        """
        return (await self.open_bound(sandbox_id, spec)).handle

    async def open_bound(self, sandbox_id: str, spec: SandboxSpec) -> BoundSandbox:
        """Open and capture the lease before yielding to another borrower."""
        spec = snapshot(spec)
        wanted = spec_key(spec)
        if (live := await self._verified(sandbox_id, wanted)) is not None:
            return live
        return await self._shared(sandbox_id, wanted, spec)

    async def attach(self, sandbox_id: str) -> Sandbox:
        """The sandbox, for a caller that does not own it and never closes it.

        One its backend reclaimed is reopened from the recorded spec. ``KeyError`` for a
        id nobody opened, or one its owner closed.
        """
        return (await self.attach_bound(sandbox_id)).handle

    async def attach_bound(self, sandbox_id: str) -> BoundSandbox:
        """Attach with an allocation receipt independent of later cache refreshes."""
        if (live := await self._verified(sandbox_id)) is not None:
            return live
        return await self._shared(sandbox_id, None, None)

    async def spec(self, sandbox_id: str) -> SandboxSpec:
        """The spec recorded with the sandbox (without its ``image``)."""
        record = await self._store.get(sandbox_id)
        if record is None:
            raise KeyError(f"no sandbox is open under {sandbox_id!r}")
        return record.spec

    async def _verified(self, sandbox_id: str, wanted: str | None = None) -> BoundSandbox | None:
        """A recent provider check is usable only under the same durable lease."""
        verified = self._live.get(sandbox_id)
        if (
            verified is not None
            and time.monotonic() - verified.at < VERIFIED_FOR_S
            and _available(verified.sandbox)
        ):
            current = await self._store.get(sandbox_id)
            if (
                current is not None
                and current.owner_id is None
                and current.same_lease(verified.record)
            ):
                _require_spec(current, wanted)
                _provider_id(verified.sandbox, current.provider_id)
                return BoundSandbox(verified.sandbox, SandboxBinding.of(current))
            self.discard(verified.record)
        return None

    async def check_binding(self, binding: SandboxBinding, handle: Sandbox) -> None:
        """An independent worker may have retired or replaced the same provider ID."""
        current = await self._store.get(binding.sandbox_id)
        if (
            current is None
            or binding != SandboxBinding.of(current)
            or handle.id != binding.provider_id
            or not _available(handle)
        ):
            raise RuntimeError("sandbox lease changed during setup")

    def discard(self, record: SandboxRecord) -> None:
        """Evict only a handle belonging to this lease."""
        live = self._live.get(record.sandbox_id)
        if live and live.record.same_lease(record):
            del self._live[record.sandbox_id]

    async def use(self, record: SandboxRecord) -> Sandbox | None:
        """Use one recorded allocation. Only positive absence permits a new allocation."""
        if not record.owner_id or not record.lease_id or record.transition:
            raise ValueError("expected an owned, ready sandbox")
        return await self._use(record)

    async def resume_bound(self, sandbox_id: str, key: str) -> BoundSandbox:
        """Resume an admitted call only on the exact allocation it observed. Never reopen."""
        current = await self._store.get(sandbox_id)
        if current is None or SandboxBinding.of(current).key != key:
            raise RuntimeError("admitted workspace was replaced")
        handle = await self._use(current)
        if handle is None:
            raise RuntimeError("admitted workspace was reclaimed")
        return BoundSandbox(handle, SandboxBinding.of(current))

    async def _use(self, record: SandboxRecord) -> Sandbox | None:
        verified = self._live.get(record.sandbox_id)
        warm = (
            verified
            if (
                verified
                and verified.record.same_lease(record)
                and time.monotonic() - verified.at < VERIFIED_FOR_S
                and _available(verified.sandbox)
            )
            else None
        )
        if warm:
            handle = warm.sandbox
        else:
            before = await self._store.get(record.sandbox_id)
            if before is None or not before.same_lease(record):
                raise RuntimeError("sandbox ownership changed before attaching")
            provider = self.provider(record.spec.backend)
            try:
                handle = await _attach(provider, record)
            except KeyError:
                self.discard(record)
                return None
        current = await self._store.get(record.sandbox_id)
        _provider_id(handle, record.provider_id)
        if current is None or not current.same_lease(record):
            raise RuntimeError("sandbox ownership changed while attaching")
        return handle if warm else self._keep(record, handle)

    async def provision(
        self, reservation: SandboxRecord, valid: Callable[[], Awaitable[bool]]
    ) -> SandboxRecord:
        """Keep a provider result accountable even when the calling activity is cancelled."""
        if (
            reservation.transition != "opening"
            or not reservation.owner_id
            or not reservation.lease_id
            or reservation.provider_id
        ):
            raise ValueError("expected an empty owned reservation")
        reservation = replace(reservation, spec=snapshot(reservation.spec))
        return await self._finish(self._provision(reservation, valid))

    async def _finish(self, work: Awaitable[_T]) -> _T:
        """Hold a strong reference until provider settlement, even after caller loss."""
        task = asyncio.ensure_future(work)
        self._settling.add(task)
        task.add_done_callback(self._finished)
        return await asyncio.shield(task)

    def _finished(self, task: asyncio.Future[Any]) -> None:
        self._settling.discard(task)
        if not task.cancelled():
            task.exception()

    async def _provision(
        self, reservation: SandboxRecord, valid: Callable[[], Awaitable[bool]]
    ) -> SandboxRecord:
        allocating = replace(reservation, transition="allocating")
        if not await self._store.exchange(reservation, allocating):
            raise AllocationClaimed("sandbox allocation already claimed")
        try:
            provider = self.provider(reservation.spec.backend)
            _validate(provider, reservation.spec, reservation.sandbox_id)
            if not await valid():
                raise RuntimeError("owner closed before allocation")
        except BaseException:
            await self._store.forget_if(allocating)
            raise
        ready, opened = await self._allocate(allocating, provider)
        self._keep(ready, opened)
        if not await valid():
            await self.retire(ready, handle=opened)
            self.discard(ready)  # cleanup may already have won before the commit reply
            raise RuntimeError("owner closed during allocation")
        return ready

    async def _allocate(
        self, allocating: SandboxRecord, provider: SandboxProvider
    ) -> tuple[SandboxRecord, Sandbox]:
        """One provider call under an exclusive durable reservation."""
        try:
            if isinstance(provider, _TaggedProvider):
                assert allocating.lease_id
                opened = await provider.open_for_lease(
                    snapshot(allocating.spec),
                    sandbox_id=allocating.sandbox_id,
                    lease_id=allocating.lease_id,
                )
            else:
                opened = await provider.open(
                    snapshot(allocating.spec), sandbox_id=allocating.sandbox_id
                )
            provider_id = _provider_id(opened)
        except BaseException:
            # The provider may have accepted a request whose answer never arrived.
            unknown = replace(allocating, transition="unknown")
            if not await self._store.exchange(allocating, unknown) and allocating.owner_id is None:
                await self._store.exchange(allocations.abandoned(allocating), unknown)
            raise
        ready = replace(allocating, provider_id=provider_id, transition=None)
        await self._finish(self._settle_open(allocating, ready, opened))
        return ready, opened

    async def _settle_open(
        self, allocating: SandboxRecord, ready: SandboxRecord, opened: Sandbox
    ) -> None:
        if not await self._publish(allocating, ready):
            if allocating.owner_id is None:
                # Only an exact, durable close request permits us to retire a late handle.
                release = replace(ready, transition="release")
                if await self._store.exchange(allocations.abandoned(allocating), release):
                    await self.retire(release, handle=opened)
            # The write may have committed and the resource may already have changed
            # hands or closed. Never infer permission to close from a missing row.
            raise RuntimeError("sandbox allocation lost its lease")

    async def _publish(self, expected: SandboxRecord, ready: SandboxRecord) -> bool:
        """Re-read a lost commit reply. Retry only under a still-exclusive allocation."""
        try:
            for attempt in (1, 2):
                try:
                    return await self._store.exchange(expected, ready)
                except Exception:
                    held = await self._store.get(ready.sandbox_id)
                    if held is None or not held.same_lease(expected):
                        return held is not None and held.same_lease(ready)
                    if attempt == 2:
                        raise
        except Exception:
            # Provider IDs and database errors can contain paths and credentials.
            logger.error(
                "actant.sandbox.publication_unknown lease=%s provider_fingerprint=%s",
                ready.lease_id,
                sha256(ready.provider_id.encode()).hexdigest(),
            )
            raise
        return False

    async def _shared(
        self, sandbox_id: str, wanted: str | None, spec: SandboxSpec | None
    ) -> BoundSandbox:
        """Concurrent callers for one sandbox share a single resolve; callers for different
        keys never wait on each other."""
        task_key = (sandbox_id, wanted)
        task = self._resolving.get(task_key)
        if task is None:
            task = asyncio.ensure_future(self._resolve(sandbox_id, spec))
            self._resolving[task_key] = task
            task.add_done_callback(lambda done: self._forget_resolve(task_key, done))
        # Shielded: one caller's cancellation must not fail the others sharing it.
        try:
            return await asyncio.shield(task)
        except asyncio.CancelledError:
            current = asyncio.current_task()
            if task.cancelled() and current is not None and not current.cancelling():
                # ``close`` cancelled the shared resolve, not this caller.
                raise RuntimeError(f"sandbox {sandbox_id} was closed while opening") from None
            raise

    def _forget_resolve(
        self, task_key: tuple[str, str | None], done: asyncio.Task[BoundSandbox]
    ) -> None:
        if self._resolving.get(task_key) is done:
            del self._resolving[task_key]
        if not done.cancelled():
            done.exception()  # every caller may have disconnected

    async def _join(self, record: SandboxRecord, wanted: str | None) -> BoundSandbox:
        _require_spec(record, wanted)
        ready = await allocations.ready(self._store, record)
        ready = await allocations.upgrade(self._store, ready)
        live = await self._use(ready)
        if live is None:
            raise RuntimeError("new sandbox was already reclaimed")
        return BoundSandbox(live, SandboxBinding.of(ready))

    async def _resolve(self, sandbox_id: str, spec: SandboxSpec | None) -> BoundSandbox:
        record = await self._store.get(sandbox_id)
        if record is None and spec is None:
            raise KeyError(f"no sandbox is open under {sandbox_id!r}")
        if record is not None:
            wanted = spec_key(spec) if spec is not None else None
            if record.owner_id is not None or record.transition is not None:
                return await self._join(record, wanted)
            _require_spec(record, wanted)
            record = await allocations.upgrade(self._store, record)
            if (live := await self._use(record)) is not None:
                return BoundSandbox(live, SandboxBinding.of(record))
            # Positive provider absence. A background opener may already be
            # restoring this exact allocation by the time we reserve it.
            if spec is None:
                spec = record.spec
        assert spec is not None
        provider = self.provider(spec.backend)
        _validate(provider, spec, sandbox_id)
        reservation = allocations.reserve(sandbox_id, spec, record)
        if not await self._store.exchange(record, reservation):
            winner = await allocations.competing(self._store, record, reservation)
            return await self._join(winner, spec_key(spec))

        await allocations.check_dispatch(self._store, reservation)
        ready, opened = await self._allocate(reservation, provider)
        current = await self._store.get(sandbox_id)
        if current is None or not current.same_lease(ready):
            raise RuntimeError("sandbox closed during allocation")
        return BoundSandbox(self._keep(ready, opened), SandboxBinding.of(ready))

    def _keep(self, record: SandboxRecord, sandbox: Sandbox) -> Sandbox:
        _provider_id(sandbox, record.provider_id)
        self._live[record.sandbox_id] = _Verified(sandbox, time.monotonic(), record)
        return sandbox

    async def close(self, sandbox_id: str) -> None:
        """Close an application-owned sandbox. An uncertain close retains its lease for retry."""
        if not await self.close_checked(sandbox_id):
            logger.warning("actant.sandbox.close_unconfirmed")

    async def close_checked(
        self, sandbox_id: str, *, binding: SandboxBinding | None = None
    ) -> bool:
        """Confirm release of a shared allocation, optionally by the original owner's receipt.

        A name-only request selects the current allocation once. A delayed
        owner should pass its binding so it cannot select a later allocation.
        """
        if binding is not None and binding.sandbox_id != sandbox_id:
            raise ValueError("sandbox binding belongs to another key")
        resolving = [task for (key, _), task in self._resolving.items() if key == sandbox_id]
        record = await self._store.get(sandbox_id)
        if record and record.owner_id is not None:
            return False
        if binding is not None:
            if record is None:
                return True
            if record.transition not in (None, "release") or binding != SandboxBinding.of(
                replace(record, transition=None)
            ):
                return False
            return await self.retire(record)
        if record and record.transition == "allocating":
            record = await allocations.request_close(self._store, record)

        # Only cancel lookups registered before this close. Never select a
        # different allocation after waiting for their cleanup to finish.
        for task in resolving:
            task.cancel()
        if resolving:
            await asyncio.wait(resolving, timeout=CANCEL_WAIT_S)
        if record is None:
            return await self._store.get(sandbox_id) is None
        return await self.retire(record)

    async def retire(self, record: SandboxRecord, *, handle: Sandbox | None = None) -> bool:
        """Exclude ownership transfer until the backend has acknowledged this exact close."""
        if record.transition not in (None, "release") or not record.provider_id:
            return False
        closing = replace(record, transition="closing", lease_id=record.lease_id or uuid4().hex)
        if not await self._store.exchange(record, closing):
            return False
        verified = self._live.get(record.sandbox_id)
        if verified and verified.record.same_lease(record):
            handle = verified.sandbox
            self.discard(record)
        # Keep the operation alive when its caller disconnects. A crashed
        # process leaves the closing marker and cannot implicitly free a key.
        return await self._finish(self._release(closing, handle))

    async def _release(self, closing: SandboxRecord, handle: Sandbox | None) -> bool:
        try:
            if handle is None:
                provider = self.provider(closing.spec.backend)
                try:
                    handle = await _attach(provider, closing)
                except KeyError:
                    return await self._store.forget_if(closing)  # already reclaimed
            _provider_id(handle, closing.provider_id)
            check = getattr(type(handle), "close_checked", None)
            if check is None:
                await handle.close()
            elif await check(handle) is not True:
                raise RuntimeError("provider did not confirm termination")
        except Exception:
            logger.warning("actant.sandbox.release_pending lease=%s", closing.lease_id)
            await self._store.exchange(closing, replace(closing, transition="release"))
            return False
        return await self._store.forget_if(closing)
