"""The Modal backend: a ``modal.Sandbox`` on its container's own disk, :data:`DISK_PATH`.

The files are gone with the sandbox: the app moves what it keeps with
:mod:`actant.infra.sandbox.files`, and no bucket key is inside. A read-only input too large
to copy can be mounted on the disk (``SandboxSpec.mounts``); its bucket keys go to the mount,
never the process. ``secret_name`` names a Modal secret holding ``AWS_ACCESS_KEY_ID`` and
``AWS_SECRET_ACCESS_KEY`` (plus ``AWS_REGION``: ``auto`` for R2, ``us-east-1`` for MinIO), or
pass them inline as ``bucket_env``.

A spec's services are served by :mod:`actant.infra.sandbox.host`, launched as the
sandbox entrypoint through :mod:`actant.infra.sandbox.entry`. Readiness is a TCP
probe on the host's port: the host binds only after the service imports. The endpoint is a
Modal connect token for that port: Modal's proxy authenticates each request and
no port is exposed publicly. The token is minted with the worker's Modal client
on first use, cached on the handle, and re-minted only when the proxy rejects it,
so nothing secret is persisted. The provider keeps the handles it made, so the
per-call ``attach`` is one ``poll``. The image must have actant and
the services' package installed.

Requires the ``modal`` extra. Imported lazily so the package stays importable
without it.
"""

from __future__ import annotations

import asyncio
import contextlib
import importlib
import json
import logging
import uuid
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from http import HTTPStatus
from typing import Any

import actant.infra.sandbox.entry as entry
import actant.infra.sandbox.host as host
from actant.infra.sandbox.access import SETUP_TIMEOUT_S, AccessSetup, SandboxAccess, run_argv
from actant.infra.temporal import heartbeating
from actant.infra.sandbox.base import (
    Endpoint,
    Entry,
    ExecResult,
    Location,
    Sandbox,
    SandboxSpec,
)
from actant.infra.sandbox.protocol import (
    Header,
    HostConfig,
    Route,
)

DISK_PATH = "/root/sandbox"
#: The longest a folder may take to snapshot: 1.8 GB in 4,400 files took 10 s.
SNAPSHOT_S = 600
THREAD_TAG = "actant_thread"
_log = logging.getLogger(__name__)
#: Slack over a command's own timeout for Modal's API round trips.
API_SLACK_S = 60
_LS = (
    "import glob, json, os, sys\n"
    "root, pattern = sys.argv[1], sys.argv[2]\n"
    "out = []\n"
    "for p in sorted(glob.glob(os.path.join(root, pattern), recursive=True)):\n"
    "    if os.path.isfile(p):\n"
    "        s = os.stat(p)\n"
    "        out.append([os.path.relpath(p, root), s.st_size, s.st_mtime])\n"
    "print(json.dumps(out))\n"
)

#: Set for each command and inherited by what it starts: how a cancelled one is found.
COMMAND_ENV = "ACTANT_COMMAND"
_KILL = f"""for p in $(grep -lsF "{COMMAND_ENV}=$1" /proc/[0-9]*/environ | cut -d/ -f3); do
  kill -KILL "$p" 2>/dev/null
done; true"""


@dataclass
class ModalSandboxProvider:
    """``app_name`` groups the sandboxes on Modal; the bucket settings are for
    a spec's ``mounts``. ``secret_name`` is a Modal secret holding the bucket's access keys.
    """

    app_name: str
    endpoint_url: str | None = None
    secret_name: str | None = None
    #: Inline bucket credentials (same keys as ``secret_name``), sent with
    #: ``modal.Secret.from_dict`` so a test needs no persisted Modal secret.
    #: ``AWS_REGION`` defaults to ``us-east-1``. Takes precedence over ``secret_name``.
    bucket_env: Mapping[str, str] | None = None
    #: The image for a spec without one: a spec reopened from its record
    #: (``actant.infra.sandbox.store``) has none, as an image is not data.
    image: Any = None
    #: Environment every sandbox of this provider gets, sent as a Modal secret and never
    #: recorded with a spec: the place for credentials the services need.
    env: Mapping[str, str] | None = None
    client: Any = None
    # ponytail: handles of closed sandboxes stay until their id is attached again
    _live: dict[str, tuple[Any, ModalSandbox]] = field(
        default_factory=dict, init=False, repr=False
    )

    async def open(self, spec: SandboxSpec, *, sandbox_id: str) -> Sandbox:
        # An open waits up to spec.ready_timeout_s on its services: the caller's activity beats.
        async with heartbeating():
            return await self._open(spec, sandbox_id)

    async def _open(self, spec: SandboxSpec, sandbox_id: str) -> Sandbox:
        modal = importlib.import_module("modal")
        app = await modal.App.lookup.aio(self.app_name, create_if_missing=True, client=self.client)
        if self.bucket_env is not None:
            bucket_secret = modal.Secret.from_dict({"AWS_REGION": "us-east-1", **self.bucket_env})
        elif self.secret_name:
            bucket_secret = modal.Secret.from_name(self.secret_name)
        else:
            bucket_secret = None
        secrets = [modal.Secret.from_name(name) for name in spec.secrets]
        if self.env:
            secrets.append(modal.Secret.from_dict(dict(self.env)))

        def mounted(source: Location) -> Any:
            return modal.CloudBucketMount(
                source.bucket,
                key_prefix=source.prefix or None,
                bucket_endpoint_url=self.endpoint_url,
                secret=bucket_secret,
                read_only=True,
            )

        volumes = {_disk(m.path): mounted(m.source) for m in spec.mounts}
        command: list[str] = []
        probe = None
        if spec.services:
            served = HostConfig(
                services=dict(spec.services), port=spec.service_port, scrub=list(spec.scrub_env)
            )
            command = ["python", "-m", entry.__name__, served.model_dump_json()]
            probe = modal.Probe.with_tcp(spec.service_port)
        sandbox = await modal.Sandbox.create.aio(
            *command,
            app=app,
            image=spec.image if spec.image is not None else self.image,
            cpu=spec.cpu,
            memory=spec.memory_mb,
            gpu=spec.gpu,
            runtime="vm" if spec.vm else "gvisor",  # named: Modal may change its default
            region=list(spec.region) if isinstance(spec.region, tuple) else spec.region,
            timeout=spec.timeout_s,
            idle_timeout=spec.idle_timeout_s,
            outbound_policy=_outbound(modal, spec),
            # The host needs these; ``exec`` removes ``scrub_env`` per command.
            secrets=secrets,
            env=dict(spec.env) or None,
            tags={THREAD_TAG: sandbox_id},
            volumes=volumes,
            workdir=DISK_PATH,
            readiness_probe=probe,
            client=self.client,
        )
        if probe is not None:
            try:
                await sandbox.wait_until_ready.aio(timeout=spec.ready_timeout_s)
            except Exception as exc:
                detail = ""
                if await sandbox.poll.aio() is not None:  # exited: its stderr is complete
                    detail = (await sandbox.stderr.read.aio())[-4000:]
                with contextlib.suppress(Exception):
                    await sandbox.terminate.aio()
                raise RuntimeError(
                    f"sandbox {sandbox_id} never became ready: {exc}\n{detail}"
                ) from exc
            except asyncio.CancelledError:
                # Not an ``Exception``: without this a sandbox cancelled before it was
                # ready runs on, unowned, until its own timeout. Shielded, so a second
                # cancellation still leaves the terminate running.
                with contextlib.suppress(Exception):
                    await asyncio.wait_for(asyncio.shield(sandbox.terminate.aio()), API_SLACK_S)
                raise
        return self._handle(sandbox, spec)

    async def attach(self, spec: SandboxSpec, provider_id: str) -> Sandbox:
        live = self._live.get(provider_id)
        if live is None:
            modal = importlib.import_module("modal")
            try:
                sandbox = await modal.Sandbox.from_id.aio(provider_id, client=self.client)
            except modal.exception.NotFoundError as exc:
                raise KeyError(provider_id) from exc
            if await sandbox.poll.aio() is not None:
                raise KeyError(provider_id)
            return self._handle(sandbox, spec)
        sandbox, handle = live
        if await sandbox.poll.aio() is not None:
            del self._live[provider_id]
            raise KeyError(provider_id)
        return handle

    def _handle(self, sandbox: Any, spec: SandboxSpec) -> ModalSandbox:
        handle = ModalSandbox(
            sandbox,
            spec.env,
            scrub_env=spec.scrub_env,
            service_port=spec.service_port if spec.services else None,
        )
        self._live[handle.id] = (sandbox, handle)
        return handle


def _outbound(modal: Any, spec: SandboxSpec) -> Any:
    """Where the sandbox may connect to; ``None`` for anywhere.

    Not ``block_network``: that also cuts the inbound connect-token proxy and
    rejects a TCP probe.
    """
    if spec.network:
        return None
    hosts = [modal.OutboundRoute.tls(domains=list(spec.hosts))] if spec.hosts else []
    return modal.OutboundPolicy(routes=[*hosts, modal.OutboundRoute.any().block()])


def _disk(path: str) -> str:
    return f"{DISK_PATH}/{path}" if path else DISK_PATH


class ModalSandbox:
    def __init__(
        self,
        sandbox: Any,
        env: Mapping[str, str],
        *,
        scrub_env: Sequence[str] = (),
        service_port: int | None = None,
    ) -> None:
        self._sandbox = sandbox
        self._env = dict(env)
        self._scrub = tuple(scrub_env)
        self.id = str(sandbox.object_id)
        self._service_port = service_port
        self._endpoint: Endpoint | None = None
        self._access = AccessSetup(DISK_PATH, self._as_root)

    async def endpoint(self, *, refresh: bool = False) -> Endpoint | None:
        """A connect token for the service port, minted once and again on ``refresh``.

        Modal documents no expiry; a token is re-minted only after the proxy answers 401.
        """
        if self._service_port is None:
            return None
        if self._endpoint is None or refresh:
            creds = await self._sandbox.create_connect_token.aio(port=self._service_port)
            self._endpoint = Endpoint(creds.url, {Header.AUTHORIZATION: f"Bearer {creds.token}"})
        return self._endpoint

    @staticmethod
    def _check(path: str) -> str:
        if path.startswith("/") or ".." in path.split("/"):
            raise ValueError(f"path escapes the sandbox: {path!r}")
        return path

    async def read(self, path: str) -> bytes:
        return await self._sandbox.filesystem.read_bytes.aio(_disk(self._check(path)))

    async def write(self, path: str, data: bytes) -> None:
        target = _disk(self._check(path))
        await self._sandbox.filesystem.make_directory.aio(target.rpartition("/")[0])
        await self._sandbox.filesystem.write_bytes.aio(data, target)

    async def ls(self, pattern: str) -> list[Entry]:
        pattern = self._check(pattern)
        result = await self.exec(["python", "-c", _LS, DISK_PATH, pattern], timeout=60)
        if result.returncode != 0:
            raise RuntimeError(f"ls failed: {result.stderr}")
        return [Entry(p, s, m) for p, s, m in json.loads(result.stdout or "[]")]

    async def exec(
        self,
        argv: Sequence[str],
        *,
        cwd: str | None = None,
        timeout: float,
        env: Mapping[str, str] | None = None,
        access: SandboxAccess | None = None,
    ) -> ExecResult:
        # The SDK drops ``None`` values from ``env`` rather than unsetting them, and
        # secrets are container-wide, so ``env -u`` (argv, no shell) removes them here.
        unset = [f"-u{name}" for name in self._scrub if name not in (env or {})]
        prefix = ["env", *unset] if unset else []
        async with heartbeating():
            if access is not None:
                await self._access.ready(access)
                argv = run_argv(access, argv)
            return await self._run([*prefix, *argv], cwd=cwd, timeout=timeout, env=env)

    async def _as_root(self, argv: list[str]) -> ExecResult:
        return await self._run(argv, timeout=SETUP_TIMEOUT_S)

    async def _run(
        self,
        argv: Sequence[str],
        *,
        cwd: str | None = None,
        timeout: float,
        env: Mapping[str, str] | None = None,
    ) -> ExecResult:
        workdir = _disk(self._check(cwd)) if cwd else DISK_PATH
        mark = uuid.uuid4().hex
        # ``timeout`` runs inside the container, so the process group dies
        # there; 124 is its exit code, the same one the local backend uses.
        starting = asyncio.ensure_future(
            self._sandbox.exec.aio(
                "timeout",
                str(int(timeout)),
                *argv,
                workdir=workdir,
                env={**self._env, **(env or {}), COMMAND_ENV: mark},
            )
        )
        try:
            process = await asyncio.shield(starting)
            stdout, stderr = await process.stdout.read.aio(), await process.stderr.read.aio()
            code = await process.wait.aio()
        except asyncio.CancelledError:
            # Shielded, so a second cancellation still leaves the kill running.
            await asyncio.shield(self._kill(starting, mark))
            raise
        return ExecResult(code, stdout, stderr, timed_out=code == 124)

    async def _kill(self, starting: asyncio.Future[Any], mark: str) -> None:
        """Kill a cancelled command and all it started, once it has started."""
        try:
            async with asyncio.timeout(API_SLACK_S):
                await starting
                killing = await self._sandbox.exec.aio("sh", "-c", _KILL, "kill", mark)
                await killing.wait.aio()
        except Exception:  # noqa: BLE001 -- the caller is told of its cancellation, not of this
            _log.warning("%r: a cancelled command was not killed", self, exc_info=True)

    async def snapshot(self, path: str) -> str:
        """Kept for 30 days. A second one of a folder holds what changed since the first."""
        async with heartbeating():
            image = await self._sandbox.snapshot_directory.aio(
                _disk(self._check(path)), timeout=SNAPSHOT_S
            )
        return str(image.object_id)

    async def restore(self, path: str, snapshot: str) -> None:
        """Mounted, so files are fetched when they are read."""
        modal = importlib.import_module("modal")
        image = modal.Image.from_id(snapshot, client=self._sandbox.client)
        target = _disk(self._check(path))
        # one restored there before is a mount, which is neither deleted nor mounted over
        if (await self.exec(["mountpoint", "-q", target], timeout=60)).returncode == 0:
            await self._sandbox.unmount_image.aio(target)
        try:
            await self._sandbox.mount_image.aio(target, image)
        except modal.exception.NotFoundError as exc:
            raise KeyError(snapshot) from exc

    async def close(self) -> None:
        """Stop the service host gracefully (its instances close), then terminate. Bounded; a
        stop that fails raises. Modal's ``terminate``, ``timeout`` and ``idle_timeout`` kill
        the container outright, so this is the only path on which ``close`` runs."""
        await self._stop_host()
        # ``terminate`` only requests the stop; wait so ``attach`` sees it finished.
        # ``wait`` raises for a sandbox that ended by timeout; that is still closed.
        await asyncio.wait_for(self._sandbox.terminate.aio(), API_SLACK_S)
        with contextlib.suppress(Exception):
            await asyncio.wait_for(self._sandbox.wait.aio(raise_on_termination=False), API_SLACK_S)

    async def _stop_host(self) -> None:
        """``POST /v1/shutdown``, which answers once the instances are closed. Best effort."""
        if self._service_port is None:
            return
        with contextlib.suppress(Exception):
            for refresh in (False, True):
                endpoint = await asyncio.wait_for(self.endpoint(refresh=refresh), API_SLACK_S)
                assert endpoint is not None
                status, _ = await asyncio.to_thread(
                    host.post, endpoint, Route.SHUTDOWN, b"{}", API_SLACK_S
                )
                if status != HTTPStatus.UNAUTHORIZED:
                    return

    def __repr__(self) -> str:
        return f"ModalSandbox({self.id!r})"
