"""The local backend: a directory on this machine, commands as subprocesses.

No isolation. It is the development backend and the one tests use; in
production the directory is whatever the operator mounted there. A spec's
services are served by a host subprocess on 127.0.0.1 with a random token.
"""

from __future__ import annotations

import asyncio
import logging
import os
import secrets
import shutil
import signal
import socket
import sys
import tempfile
import uuid
from collections import defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path

import actant.infra.sandbox.host as host
from actant.infra.sandbox.access import (
    SETUP_TIMEOUT_S,
    AccessSetup,
    SandboxAccess,
    enforceable,
    run_argv,
)
from actant.infra.sandbox.base import Endpoint, Entry, ExecResult, Sandbox, SandboxSpec
from actant.infra.sandbox.command import run_command, signal_group
from actant.infra.sandbox.protocol import Header, HostConfig

#: How long a host may take to import its services and bind.
HOST_START_TIMEOUT_S = 60
#: Where folders' snapshots are kept, beside the sandboxes.
SNAPSHOTS = ".snapshots"
#: :mod:`actant.infra.sandbox.entry`, named not imported: running a module this package imports
#: with ``-m`` would load it twice.
ENTRY_MODULE = "actant.infra.sandbox.entry"

_log = logging.getLogger(__name__)


def _environment(env: Mapping[str, str]) -> dict[str, str]:
    # ``python`` in argv is this interpreter: the one the services' own package is
    # installed in, which is what a container backend bakes into its image.
    return {
        **os.environ,
        "PATH": str(Path(sys.executable).parent) + os.pathsep + os.environ.get("PATH", ""),
        **env,
    }


class LocalSandbox:
    def __init__(
        self,
        root: Path,
        env: Mapping[str, str] | None = None,
        scrub_env: Sequence[str] = (),
        *,
        service_host: ServiceHost | None = None,
    ) -> None:
        self.root = root.resolve()
        self.id = str(self.root)
        self._host = service_host
        self._env = dict(env or {})
        self._scrub = tuple(scrub_env)
        self._access = AccessSetup(str(self.root), self._as_root)
        self._warned = False

    def _path(self, path: str) -> Path:
        target = (self.root / path).resolve()
        if target != self.root and self.root not in target.parents:
            raise ValueError(f"path escapes the sandbox: {path!r}")
        return target

    async def read(self, path: str) -> bytes:
        return await asyncio.to_thread(self._path(path).read_bytes)

    async def write(self, path: str, data: bytes) -> None:
        target = self._path(path)

        def _write() -> None:
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(data)

        await asyncio.to_thread(_write)

    async def ls(self, pattern: str) -> list[Entry]:
        if pattern.startswith("/") or ".." in pattern.split("/"):
            raise ValueError(f"path escapes the sandbox: {pattern!r}")

        def _ls() -> list[Entry]:
            entries = []
            for match in sorted(self.root.glob(pattern)):
                if match.is_file() and self.root in match.resolve().parents:
                    stat = match.stat()
                    entries.append(
                        Entry(str(match.relative_to(self.root)), stat.st_size, stat.st_mtime)
                    )
            return entries

        return await asyncio.to_thread(_ls)

    async def exec(
        self,
        argv: Sequence[str],
        *,
        cwd: str | None = None,
        timeout: float,
        env: Mapping[str, str] | None = None,
        access: SandboxAccess | None = None,
    ) -> ExecResult:
        """With ``access``, the command runs as the agent's user where this process is root
        (a container); elsewhere, a developer's machine, it runs as this user, unenforced."""
        if access is not None and enforceable():
            await self._access.ready(access)
            argv = run_argv(access, argv)
        elif access is not None and not self._warned:
            _log.warning(
                "%s: not root, so sandbox access for %r is not enforced", self.id, access.user
            )
            self._warned = True
        inherited = {k: v for k, v in _environment(self._env).items() if k not in self._scrub}
        return await self._run(
            argv,
            cwd=self._path(cwd) if cwd else self.root,
            timeout=timeout,
            env={**inherited, **(env or {})},
        )

    async def _as_root(self, argv: list[str]) -> ExecResult:
        return await self._run(argv, cwd=self.root, timeout=SETUP_TIMEOUT_S, env=_environment({}))

    async def _run(
        self, argv: Sequence[str], *, cwd: Path, timeout: float, env: Mapping[str, str]
    ) -> ExecResult:
        done = await run_command(argv, timeout=timeout, cwd=cwd, env=env)
        stdout, stderr = done.stdout.decode(errors="replace"), done.stderr.decode(errors="replace")
        if done.returncode is None:
            return ExecResult(124, stdout, stderr + "\nTimed out.\n", timed_out=True)
        return ExecResult(done.returncode, stdout, stderr)

    async def endpoint(self, *, refresh: bool = False) -> Endpoint | None:
        """The host's fixed loopback URL and token; nothing to refresh."""
        del refresh
        return self._host.endpoint if self._host is not None else None

    async def snapshot(self, path: str) -> str:
        """A copy beside the sandboxes' directories."""
        kept = self.root.parent / SNAPSHOTS / uuid.uuid4().hex
        await asyncio.to_thread(shutil.copytree, self._path(path), kept, symlinks=True)
        return kept.name

    async def restore(self, path: str, snapshot: str) -> None:
        kept, target = self.root.parent / SNAPSHOTS / snapshot, self._path(path)
        if not kept.is_dir():
            raise KeyError(snapshot)

        def put() -> None:
            shutil.rmtree(target, ignore_errors=True)
            shutil.copytree(kept, target, symlinks=True)

        await asyncio.to_thread(put)

    async def close(self) -> None:
        """Stop the service host, if any. The directory is the durable root."""
        if self._host is not None:
            await self._host.stop()


class ServiceHost:
    """The process on 127.0.0.1 that serves a spec's services from its sandbox's directory."""

    def __init__(self, process: asyncio.subprocess.Process, port: int, token: str) -> None:
        self._process = process
        self.endpoint = Endpoint(
            f"http://127.0.0.1:{port}", {Header.AUTHORIZATION: f"Bearer {token}"}
        )

    @classmethod
    async def start(cls, spec: SandboxSpec, root: Path) -> ServiceHost:
        """Launch the host on a free port, and return once it listens."""
        token = secrets.token_urlsafe(32)
        services = dict(spec.services or {})
        config = HostConfig(services=services, bind="127.0.0.1", scrub=list(spec.scrub_env))
        env = {**_environment(spec.env), host.TOKEN_ENV: token}
        process, port = await launch_host(config, cwd=root, env=env)
        return cls(process, port, token)

    @property
    def running(self) -> bool:
        return self._process.returncode is None

    async def stop(self) -> None:
        await _stop(self._process)


async def launch_host(
    config: HostConfig, *, cwd: Path, env: Mapping[str, str], stderr: int | None = None
) -> tuple[asyncio.subprocess.Process, int]:
    """Start the entrypoint with ``config`` on a free port; the process and its port, once it
    accepts connections."""
    ours, theirs = socket.socketpair()
    with theirs:
        served = config.model_copy(update={"port": 0, "ready_fd": theirs.fileno()})
        process = await asyncio.create_subprocess_exec(
            sys.executable,
            "-m",
            ENTRY_MODULE,
            served.model_dump_json(),
            cwd=cwd,
            env=env,
            stdin=asyncio.subprocess.DEVNULL,
            stderr=stderr,
            pass_fds=(theirs.fileno(),),
            start_new_session=True,
        )
    port = b""
    reader, writer = await asyncio.open_connection(sock=ours)
    try:
        # Its end closes with it: a host that dies while starting is an empty read.
        port = await asyncio.wait_for(reader.read(), HOST_START_TIMEOUT_S)
    except TimeoutError:
        pass
    finally:
        writer.close()
        if not port:
            await _stop(process)
    if not port:
        raise RuntimeError(
            f"service host for {config.services} did not start (exit {process.returncode})"
        )
    return process, int(port)


async def _stop(process: asyncio.subprocess.Process) -> None:
    signal_group(process, signal.SIGTERM)
    try:
        await asyncio.wait_for(process.wait(), 10)
    except TimeoutError:
        signal_group(process, signal.SIGKILL)
        await process.wait()


class LocalSandboxProvider:
    """Sandboxes under ``spec.mount`` (or ``root``, or a temp dir), one directory per key.

    Service hosts live as long as this provider's process; ``attach`` reuses a
    running one and restarts a dead one.
    """

    def __init__(self, root: Path | None = None) -> None:
        self.root = root
        self._hosts: dict[Path, ServiceHost] = {}
        self._starting: defaultdict[Path, asyncio.Lock] = defaultdict(asyncio.Lock)

    async def open(self, spec: SandboxSpec, *, sandbox_id: str) -> Sandbox:
        base = Path(spec.mount) if spec.mount else (self.root or Path(tempfile.mkdtemp("-actant")))
        root = base / sandbox_id
        root.mkdir(parents=True, exist_ok=True)
        return await self._sandbox(spec, root)

    async def attach(self, spec: SandboxSpec, provider_id: str) -> Sandbox:
        root = Path(provider_id)
        if not root.is_dir():
            raise KeyError(provider_id)
        return await self._sandbox(spec, root)

    async def _sandbox(self, spec: SandboxSpec, root: Path) -> LocalSandbox:
        root = root.resolve()
        if not spec.services:
            return LocalSandbox(root, spec.env, spec.scrub_env)
        async with self._starting[root]:  # one host per directory, however many ask at once
            running = self._hosts.get(root)
            if running is None or not running.running:
                running = self._hosts[root] = await ServiceHost.start(spec, root)
        return LocalSandbox(root, spec.env, spec.scrub_env, service_host=running)
