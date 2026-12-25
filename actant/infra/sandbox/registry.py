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
import json
import logging
import time
from collections.abc import Mapping
from dataclasses import dataclass

from actant.infra.sandbox.base import Sandbox, SandboxKeeper, SandboxProvider, SandboxSpec
from actant.infra.sandbox.store import SandboxRecord, SandboxStore, spec_to_json

logger = logging.getLogger(__name__)

# How long a verified handle is served without asking the backend again. A
# backend reclaims a sandbox after minutes idle, so one verified seconds ago
# was not reclaimed for idleness; attaching on every call instead put a Modal
# poll in front of every tool call.
VERIFIED_FOR_S = 5.0
#: How long ``close`` waits for a cancelled in-flight resolve to clean up.
CANCEL_WAIT_S = 60.0


@dataclass
class _Verified:
    sandbox: Sandbox
    at: float


class SandboxRegistry:
    def __init__(
        self,
        providers: Mapping[str, SandboxProvider],
        store: SandboxStore,
        *,
        keepers: Mapping[str, SandboxKeeper] | None = None,
    ) -> None:
        """``keepers`` are by backend, as ``providers`` are; most have none."""
        self._providers = dict(providers)
        self._keepers = dict(keepers or {})
        self._store = store
        self._live: dict[str, _Verified] = {}
        # The spec this process last saw recorded per sandbox, as JSON: an owner's open with
        # the same spec is served from the cache, one with another spec records it.
        self._recorded: dict[str, str] = {}
        # One resolve per sandbox and spec at a time, shared by every caller waiting on it.
        self._resolving: dict[tuple[str, str | None], asyncio.Task[Sandbox]] = {}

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
        wanted = _json(spec)
        if (
            self._recorded.get(sandbox_id) == wanted
            and (live := self._verified(sandbox_id)) is not None
        ):
            return live
        return await self._shared(sandbox_id, wanted, spec)

    async def attach(self, sandbox_id: str) -> Sandbox:
        """The sandbox, for a caller that does not own it and never closes it.

        One its backend reclaimed is reopened from the recorded spec. ``KeyError`` for a
        id nobody opened, or one its owner closed.
        """
        if (live := self._verified(sandbox_id)) is not None:
            return live
        return await self._shared(sandbox_id, None, None)

    async def live(self, sandbox_id: str) -> Sandbox | None:
        """The sandbox if it is running now, never opening one."""
        record = await self._store.get(sandbox_id)
        return None if record is None else await self._running(record)

    async def spec(self, sandbox_id: str) -> SandboxSpec:
        """The spec recorded with the sandbox (without its ``image``)."""
        record = await self._store.get(sandbox_id)
        if record is None:
            raise KeyError(f"no sandbox is open under {sandbox_id!r}")
        return record.spec

    def _verified(self, sandbox_id: str) -> Sandbox | None:
        """A handle verified within :data:`VERIFIED_FOR_S`, served without asking the
        backend again; past that it is asked, so a reclaimed sandbox is noticed."""
        verified = self._live.get(sandbox_id)
        if verified is not None and time.monotonic() - verified.at < VERIFIED_FOR_S:
            return verified.sandbox
        return None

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
        """The recorded sandbox, or a new one if there is none its backend still has. When
        another worker records one first, that one is used and ours is closed."""
        if spec is None:
            record = await self._store.get(sandbox_id)
        else:
            record = await self._store.reserve(sandbox_id, spec)
        if record is None:
            raise KeyError(f"no sandbox is open under {sandbox_id!r}")
        use = spec or record.spec
        if (live := await self._adopt(record, spec)) is not None:
            return live
        if record.provider_id is not None:
            logger.warning("sandbox %s is gone: another is opened in its place", sandbox_id)
        opened = await self.provider(use.backend).open(use, sandbox_id=sandbox_id)
        keeper = self._keepers.get(use.backend)
        try:
            if keeper is not None:
                await keeper.fill(sandbox_id, opened)
            held = await self._store.claim(
                sandbox_id,
                expected=record.provider_id,
                provider_id=opened.id,
                spec=use,
            )
        except BaseException:  # unrecorded, nothing else would ever close it
            await asyncio.shield(_discard(opened))
            raise
        if held is not None and held.provider_id == opened.id:
            return self._keep(sandbox_id, opened, use)
        await _discard(opened)
        if held is not None and (live := await self._adopt(held, spec)) is not None:
            return live
        raise KeyError(f"sandbox {sandbox_id} was closed or replaced while it was opened")

    async def _adopt(self, record: SandboxRecord, spec: SandboxSpec | None) -> Sandbox | None:
        """The recorded sandbox, its owner's new ``spec`` recorded with it. None when none is
        open yet, its backend no longer has it, or it was closed or replaced meanwhile."""
        if record.provider_id is None:
            return None
        use = spec or record.spec
        provider = self.provider(use.backend)
        try:
            sandbox = await provider.attach(use, record.provider_id)
        except KeyError:
            return None
        if _json(use) != _json(record.spec):
            held = await self._store.claim(
                record.sandbox_id,
                expected=record.provider_id,
                provider_id=record.provider_id,
                spec=use,
            )
            if held is None or held.provider_id != record.provider_id:
                return None
        return self._keep(record.sandbox_id, sandbox, use)

    def _keep(self, sandbox_id: str, sandbox: Sandbox, spec: SandboxSpec) -> Sandbox:
        self._live[sandbox_id] = _Verified(sandbox, time.monotonic())
        self._recorded[sandbox_id] = _json(spec)
        return sandbox

    async def close(self, sandbox_id: str) -> None:
        """For the sandbox's owner: stop it wherever it was opened, then forget its record.

        One its backend already reclaimed is closed. A close that fails raises with the
        record kept, so it can be made again. An in-flight resolve is cancelled, and waited
        for at most :data:`CANCEL_WAIT_S` while it terminates what it was opening.
        """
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
        self._recorded.pop(sandbox_id, None)
        self._live.pop(sandbox_id, None)
        record = await self._store.get(sandbox_id)
        if record is not None and record.provider_id is None:
            if await self._store.forget(sandbox_id, provider_id=None):
                return  # whoever is opening it finds no record, and closes what it opened
            record = await self._store.get(sandbox_id)
        if record is None or record.provider_id is None:
            return
        if (sandbox := await self._running(record)) is not None:
            if (keeper := self._keepers.get(record.spec.backend)) is not None:
                await keeper.keep(sandbox_id, sandbox)
            await sandbox.close()
        else:
            logger.warning("sandbox %s was gone before it was closed: nothing kept", sandbox_id)
        await self._store.forget(sandbox_id, provider_id=record.provider_id)

    async def _running(self, record: SandboxRecord) -> Sandbox | None:
        if record.provider_id is None:
            return None
        try:
            return await self.provider(record.spec.backend).attach(record.spec, record.provider_id)
        except KeyError:  # its backend already reclaimed it
            return None


async def _discard(sandbox: Sandbox) -> None:
    """Close a sandbox opened here that lost its id to another. Nothing records it, so one
    that cannot be closed runs until its backend's idle timeout."""
    try:
        await sandbox.close()
    except Exception:  # noqa: BLE001 -- the caller goes on with the sandbox that won
        logger.warning("a surplus sandbox was not closed: %r", sandbox, exc_info=True)


def _json(spec: SandboxSpec) -> str:
    return json.dumps(spec_to_json(spec), sort_keys=True)
