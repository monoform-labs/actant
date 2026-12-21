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
import contextlib
from hashlib import sha256
import json
import logging
import time
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass, replace
from typing import Protocol, runtime_checkable
from uuid import uuid4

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
        if record.transition is not None or not record.provider_id:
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


@runtime_checkable
class _TaggedProvider(Protocol):
    async def open_for_lease(
        self, spec: SandboxSpec, *, sandbox_id: str, lease_id: str
    ) -> Sandbox: ...


class AllocationClaimed(RuntimeError):
    """A competing worker claimed the opening lease before we called the provider."""


class SandboxRegistry:
    def __init__(self, providers: Mapping[str, SandboxProvider], store: SandboxStore) -> None:
        self._providers = dict(providers)
        self._store = store
        self._live: dict[str, _Verified] = {}
        # The spec this process last saw recorded per sandbox, as JSON: an owner's open with
        # the same spec is served from the cache, one with another spec records it.
        self._recorded: dict[str, str] = {}
        # One resolve per sandbox and spec at a time, shared by every caller waiting on it.
        self._resolving: dict[tuple[str, str | None], asyncio.Task[Sandbox]] = {}

        self._allocations: set[asyncio.Task[SandboxRecord]] = set()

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

        Idempotent, so a retried open reaches the same sandbox. ``spec`` is recorded with
        it: a live sandbox keeps running as it was opened, and ``spec`` is what it reopens
        with if its backend reclaims it.
        """
        spec = snapshot(spec)
        wanted = spec_key(spec)
        if (
            self._recorded.get(sandbox_id) == wanted
            and (live := await self._verified(sandbox_id)) is not None
        ):
            return live
        return await self._shared(sandbox_id, wanted, spec)

    async def attach(self, sandbox_id: str) -> Sandbox:
        """The sandbox, for a caller that does not own it and never closes it.

        One its backend reclaimed is reopened from the recorded spec. ``KeyError`` for a
        id nobody opened, or one its owner closed.
        """
        if (live := await self._verified(sandbox_id)) is not None:
            return live
        return await self._shared(sandbox_id, None, None)

    async def spec(self, sandbox_id: str) -> SandboxSpec:
        """The spec recorded with the sandbox (without its ``image``)."""
        record = await self._store.get(sandbox_id)
        if record is None:
            raise KeyError(f"no sandbox is open under {sandbox_id!r}")
        return record.spec

    async def _verified(self, sandbox_id: str) -> Sandbox | None:
        """A recent provider check is usable only under the same durable lease."""
        verified = self._live.get(sandbox_id)
        if verified is not None and time.monotonic() - verified.at < VERIFIED_FOR_S:
            current = await self._store.get(sandbox_id)
            if (
                current is not None
                and current.owner_id is None
                and current.same_lease(verified.record)
            ):
                return verified.sandbox
            self.discard(verified.record)
        return None

    def binding(self, sandbox_id: str, handle: Sandbox) -> SandboxBinding:
        """Capture the actual handle returned by this registry before starting setup."""
        verified = self._live.get(sandbox_id)
        if (
            not verified
            or verified.sandbox is not handle
            or handle.id != verified.record.provider_id
        ):
            raise RuntimeError("sandbox handle changed before use")
        return SandboxBinding.of(verified.record)

    async def check_binding(self, binding: SandboxBinding, handle: Sandbox) -> None:
        """An independent worker may have retired or replaced the same provider ID."""
        current = await self._store.get(binding.sandbox_id)
        if (
            current is None
            or binding != SandboxBinding.of(current)
            or handle.id != binding.provider_id
        ):
            raise RuntimeError("sandbox lease changed during setup")

    def discard(self, record: SandboxRecord) -> None:
        """Evict only a handle belonging to this lease."""
        live = self._live.get(record.sandbox_id)
        if live and live.record.same_lease(record):
            del self._live[record.sandbox_id]
            self._recorded.pop(record.sandbox_id, None)

    async def use(self, record: SandboxRecord) -> Sandbox | None:
        """Use one recorded allocation. Only positive absence permits a new allocation."""
        if not record.owner_id or not record.lease_id or record.transition:
            raise ValueError("expected an owned, ready sandbox")
        return await self._use(record)

    async def resume(self, sandbox_id: str, key: str) -> Sandbox:
        """Resume an admitted call only on the exact allocation it observed. Never reopen."""
        current = await self._store.get(sandbox_id)
        if current is None or SandboxBinding.of(current).key != key:
            raise RuntimeError("admitted workspace was replaced")
        handle = await self._use(current)
        if handle is None:
            raise RuntimeError("admitted workspace was reclaimed")
        return handle

    async def _use(self, record: SandboxRecord) -> Sandbox | None:
        verified = self._live.get(record.sandbox_id)
        warm = (
            verified
            if (
                verified
                and verified.record.same_lease(record)
                and time.monotonic() - verified.at < VERIFIED_FOR_S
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
                handle = await provider.attach(snapshot(record.spec), record.provider_id)
            except KeyError:
                self.discard(record)
                return None
        current = await self._store.get(record.sandbox_id)
        if current is None or not current.same_lease(record) or handle.id != record.provider_id:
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
        task = asyncio.create_task(self._provision(reservation, valid))
        self._allocations.add(task)
        task.add_done_callback(self._provisioned)
        return await asyncio.shield(task)

    def _provisioned(self, task: asyncio.Task[SandboxRecord]) -> None:
        self._allocations.discard(task)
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
            if not await valid():
                raise RuntimeError("owner closed before allocation")
        except BaseException:
            await self._store.forget_if(allocating)
            raise
        try:
            if isinstance(provider, _TaggedProvider):
                assert reservation.lease_id
                opened = await provider.open_for_lease(
                    snapshot(reservation.spec),
                    sandbox_id=reservation.sandbox_id,
                    lease_id=reservation.lease_id,
                )
            else:
                opened = await provider.open(
                    snapshot(reservation.spec), sandbox_id=reservation.sandbox_id
                )
            if not opened.id:
                raise RuntimeError("provider did not return an allocation ID")
        except BaseException:
            # The provider may have accepted a request whose answer never arrived.
            await self._store.exchange(allocating, replace(allocating, transition="unknown"))
            raise
        ready = replace(allocating, provider_id=opened.id, transition=None)
        if not await self._publish(allocating, ready):
            await self._discard_opened(ready, opened)
            raise RuntimeError("sandbox allocation lost its lease")
        self._keep(ready, opened)
        if not await valid():
            await self.retire(ready, handle=opened)
            self.discard(ready)  # cleanup may already have won before the commit reply
            raise RuntimeError("owner closed during allocation")
        return ready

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
            # The new handle may already be in use. Keep the reservation and
            # the exact provider identity for an explicit recovery decision.
            logger.error(
                "actant.sandbox.publication_unknown lease=%s provider_id=%s",
                ready.lease_id,
                ready.provider_id,
                exc_info=True,
            )
            raise
        return False

    async def _shared(
        self, sandbox_id: str, wanted: str | None, spec: SandboxSpec | None
    ) -> Sandbox:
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
        self, task_key: tuple[str, str | None], done: asyncio.Task[Sandbox]
    ) -> None:
        if self._resolving.get(task_key) is done:
            del self._resolving[task_key]

    async def _resolve(self, sandbox_id: str, spec: SandboxSpec | None) -> Sandbox:
        while True:
            # The recorded id, not a cached one: another worker may have replaced it.
            record = await self._store.get(sandbox_id)
            if record is not None:
                if record.owner_id is not None or record.transition is not None:
                    raise RuntimeError(f"sandbox {sandbox_id!r} is reserved")
                use = spec if spec is not None else record.spec
            elif spec is not None:
                use = spec
            else:
                raise KeyError(f"no sandbox is open under {sandbox_id!r}")
            provider = self.provider(use.backend)
            sandbox = None
            if record is not None:
                with contextlib.suppress(KeyError):
                    sandbox = await provider.attach(snapshot(use), record.provider_id)
            if sandbox is not None and record is not None:
                if spec is not None and spec_key(spec) != spec_key(record.spec):
                    updated = replace(record, spec=spec, lease_id=uuid4().hex)
                    if not await self._store.exchange(record, updated):
                        raise RuntimeError(f"sandbox {sandbox_id!r} changed while attaching")
                    record = updated
                current = await self._store.get(sandbox_id)
                if current is None:
                    raise KeyError(f"sandbox {sandbox_id} was closed while attaching")
                if not current.same_lease(record):
                    continue
                return self._keep(record, sandbox)
            opened = await provider.open(snapshot(use), sandbox_id=sandbox_id)
            candidate = SandboxRecord(sandbox_id, opened.id, use, lease_id=uuid4().hex)
            try:
                published = await self._store.exchange(record, candidate)
            except BaseException:
                # A cancelled or timed-out commit may have succeeded. Never close the winner.
                await asyncio.shield(self._discard_opened(candidate, opened))
                raise
            if not published:
                held = await self._discard_opened(candidate, opened)
                if held is None:
                    raise KeyError(f"sandbox {sandbox_id} was closed while it was reopened")
                if record is not None and held.same_lease(record):
                    raise RuntimeError("store rejected an unchanged sandbox lease")
                continue
            return self._keep(candidate, opened)

    async def _discard_opened(
        self, candidate: SandboxRecord, opened: Sandbox
    ) -> SandboxRecord | None:
        held = await self._store.get(candidate.sandbox_id)
        if held is None or held.provider_id != opened.id:
            with contextlib.suppress(Exception):
                await opened.close()
        return held

    def _keep(self, record: SandboxRecord, sandbox: Sandbox) -> Sandbox:
        self._live[record.sandbox_id] = _Verified(sandbox, time.monotonic(), record)
        self._recorded[record.sandbox_id] = spec_key(record.spec)
        return sandbox

    async def close(self, sandbox_id: str) -> None:
        """Close an application-owned sandbox. An uncertain close retains its lease for retry."""
        resolving = [
            self._resolving.pop(task_key)
            for task_key in [k for k in self._resolving if k[0] == sandbox_id]
        ]
        for task in resolving:
            task.cancel()
        if resolving:
            await asyncio.wait(resolving, timeout=CANCEL_WAIT_S)
        for task in resolving:
            if task.done() and not task.cancelled():
                task.exception()  # retrieved: its callers already saw it
        record = await self._store.get(sandbox_id)
        if record and record.owner_id is None:
            await self.retire(record)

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
        return await asyncio.shield(self._release(closing, handle))

    async def _release(self, closing: SandboxRecord, handle: Sandbox | None) -> bool:
        try:
            if handle is None:
                provider = self.provider(closing.spec.backend)
                try:
                    handle = await provider.attach(snapshot(closing.spec), closing.provider_id)
                except KeyError:
                    return await self._store.forget_if(closing)  # already reclaimed
            if handle.id != closing.provider_id:
                raise RuntimeError("provider returned another sandbox")
            check = getattr(type(handle), "close_checked", None)
            if check is None:
                await handle.close()
            elif not await check(handle):
                raise RuntimeError("provider did not confirm termination")
        except Exception:
            logger.warning(
                "actant.sandbox.release_pending key=%s", closing.sandbox_id, exc_info=True
            )
            await self._store.exchange(closing, replace(closing, transition="release"))
            return False
        return await self._store.forget_if(closing)
