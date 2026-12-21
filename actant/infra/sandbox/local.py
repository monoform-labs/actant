"""The local backend: a directory on this machine, commands as subprocesses.

No isolation. It is the development backend and the one tests use; in
production the directory is whatever the operator mounted there. A spec's
services are served by a host subprocess on 127.0.0.1 with a random token.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import os
import secrets
import signal
import stat
import sys
import tempfile
from collections.abc import Mapping, Sequence, Coroutine, Iterator
from typing import Any
from pathlib import Path
from weakref import WeakValueDictionary

import actant.infra.sandbox.host as host
from actant.infra.sandbox.access import (
    SETUP_TIMEOUT_S,
    AccessSetup,
    SandboxAccess,
    enforceable,
    run_argv,
)
from actant.infra.sandbox.base import Endpoint, Entry, ExecResult, Sandbox, SandboxSpec
from actant.infra.sandbox.protocol import EntryConfig, Header, HostConfig

#: How long a host may take to import its services and bind.
HOST_START_TIMEOUT_S = 60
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
        endpoint: Endpoint | None = None,
        host_process: asyncio.subprocess.Process | None = None,
    ) -> None:
        self.root = root.resolve()
        self.id = str(self.root)
        self._endpoint = endpoint
        self.host_process = host_process
        self._stopping = asyncio.Lock()
        self._env = dict(env or {})
        self._scrub = tuple(scrub_env)
        self._access = AccessSetup(str(self.root), self._as_root)
        self._warned = False

    def cache_valid(self) -> bool:
        return self.host_process is None or self.host_process.returncode is None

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
        process = await asyncio.create_subprocess_exec(
            *argv,
            cwd=cwd,
            env=env,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            start_new_session=True,
        )
        try:
            stdout, stderr = await asyncio.wait_for(process.communicate(), timeout)
        except (TimeoutError, asyncio.CancelledError):
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            stdout, stderr = await process.communicate()
            return ExecResult(
                124,
                stdout.decode(errors="replace"),
                stderr.decode(errors="replace") + "\nTimed out.\n",
                timed_out=True,
            )
        return ExecResult(
            process.returncode or 0,
            stdout.decode(errors="replace"),
            stderr.decode(errors="replace"),
        )

    async def sync(self, paths: Sequence[str] | None = None) -> ExecResult:
        """The directory is already durable; nothing to push. ``paths`` are checked."""
        for path in paths or ():
            self._path(path)
        return ExecResult(0, "", "")

    async def endpoint(self, *, refresh: bool = False) -> Endpoint | None:
        """The host's fixed loopback URL and token; nothing to refresh."""
        del refresh
        return self._endpoint

    async def close(self) -> None:
        """Stop the service host and every process it started, if any. The directory is the
        durable root."""
        async with self._stopping:
            process = self.host_process
            if process is None or process.returncode is not None:
                return
            # A child left holding stdout can keep wait() from returning.
            _signal_group(process, signal.SIGTERM)
            try:
                await asyncio.wait_for(process.wait(), 10)
            except TimeoutError:
                _signal_group(process, signal.SIGKILL)
                await process.wait()


def _signal_group(process: asyncio.subprocess.Process, signum: int) -> None:
    with contextlib.suppress(ProcessLookupError):
        os.killpg(process.pid, signum)


class _HostActive(RuntimeError):
    """Another local service process owns this workspace."""


@contextlib.contextmanager
def _exclusive_host(root: Path) -> Iterator[int]:
    """Keep the directory locked in the service process even if its worker exits."""
    import fcntl

    fd = os.open(root, os.O_RDONLY | os.O_DIRECTORY)
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise _HostActive("another local service host already owns the workspace") from None
        yield fd
    finally:
        # The parent closes only its copy. Unlocking here would also
        # release the lock held on the child's inherited descriptor.
        os.close(fd)


async def _launch(
    root: Path, argv: list[str], environment: dict[str, str]
) -> asyncio.subprocess.Process:
    with _exclusive_host(root) as fd:
        return await asyncio.create_subprocess_exec(
            *argv,
            cwd=root,
            env=environment,
            stdout=asyncio.subprocess.PIPE,
            start_new_session=True,
            pass_fds=(fd,),
        )


async def start_host(spec: SandboxSpec, root: Path) -> tuple[Endpoint, asyncio.subprocess.Process]:
    """Launch the host for ``spec.services`` in ``root`` on a free port; return once it listens."""
    assert spec.services
    token = secrets.token_urlsafe(32)
    config = EntryConfig(
        host=HostConfig(
            services=dict(spec.services),
            port=0,
            bind="127.0.0.1",
            scrub=list(spec.scrub_env),
        )
    )
    argv = [sys.executable, "-m", ENTRY_MODULE, config.model_dump_json()]
    launching = asyncio.create_task(
        _launch(root, argv, {**_environment(spec.env), host.TOKEN_ENV: token})
    )
    try:
        async with asyncio.timeout(HOST_START_TIMEOUT_S):
            process = await asyncio.shield(launching)
            assert process.stdout is not None
            line = await process.stdout.readline()
            prefix, _, port = line.decode().strip().partition(" ")
            if (
                prefix != host.READY_PREFIX
                or not port.isascii()
                or not port.isdecimal()
                or len(port) > 5
                or not 0 < int(port) <= 65535
            ):
                raise ValueError("invalid readiness response")
    except BaseException as error:
        # Even a cancellation during spawn can leave a live process. Keep
        # reaping it if a second cancellation interrupts our own cleanup.
        cleanup = _track(_stop_starting(launching))
        await asyncio.shield(cleanup)
        if not isinstance(error, Exception) or isinstance(error, _HostActive):
            raise
        raise RuntimeError("service host did not start") from None
    # Keep reading: a service method that prints would otherwise fill the pipe and stall the host.
    _track(_forward(process.stdout))
    endpoint = Endpoint(f"http://127.0.0.1:{port}", {Header.AUTHORIZATION: f"Bearer {token}"})
    return endpoint, process


_drains: set[asyncio.Task[None]] = set()


def _track(work: Coroutine[Any, Any, None]) -> asyncio.Task[None]:
    def finished(task: asyncio.Task[None]) -> None:
        _drains.discard(task)
        if not task.cancelled() and task.exception() is not None:
            _log.warning("service host background cleanup failed")

    task = asyncio.create_task(work)
    _drains.add(task)
    task.add_done_callback(finished)
    return task


async def _stop_starting(launching: asyncio.Task[asyncio.subprocess.Process]) -> None:
    try:
        process = await launching
    except Exception:
        return  # spawn failed before there was a child to stop
    if process.returncode is None:
        _signal_group(process, signal.SIGKILL)
    # Drain any buffered startup output so a full pipe cannot block wait().
    await process.communicate()


async def _forward(stream: asyncio.StreamReader) -> None:
    while line := await stream.readline():
        sys.stdout.write(line.decode(errors="replace"))


class LocalSandboxProvider:
    """Sandboxes under ``spec.mount`` (or ``root``, or a temp dir), one directory per key.

    Service hosts live as long as this provider's process; ``attach`` reuses a
    running one and restarts a dead one.
    """

    def __init__(self, root: Path | None = None) -> None:
        self.root = root
        self._live: dict[Path, LocalSandbox] = {}
        self._starting: WeakValueDictionary[Path, asyncio.Lock] = WeakValueDictionary()

    def _base(self, spec: SandboxSpec) -> Path | None:
        return Path(spec.mount) if spec.mount else self.root

    def validate_workspace(self, spec: SandboxSpec, *, sandbox_id: str) -> None:
        """Each key names one direct directory. Aliases could share files and hosts."""
        if (
            not sandbox_id.strip()
            or not sandbox_id.isprintable()
            or sandbox_id in (".", "..")
            or Path(sandbox_id).name != sandbox_id
        ):
            raise ValueError("a local sandbox key must be one directory name")
        base = self._base(spec)
        if base is not None and (base / sandbox_id).is_symlink():
            raise ValueError("a local sandbox key cannot be a directory alias")

    async def open(self, spec: SandboxSpec, *, sandbox_id: str) -> Sandbox:
        self.validate_workspace(spec, sandbox_id=sandbox_id)
        base = self._base(spec) or Path(tempfile.mkdtemp("-actant"))
        root = base.resolve() / sandbox_id
        root.mkdir(parents=True, exist_ok=True)
        if root.resolve() != root:
            raise RuntimeError("local workspace changed while opening")
        return await self._sandbox(spec, root)

    def _recorded(self, spec: SandboxSpec, provider_id: str, sandbox_id: str) -> Path:
        self.validate_workspace(spec, sandbox_id=sandbox_id)
        path = Path(provider_id)
        base = self._base(spec)
        if base is None:
            base = path.parent
            if base.parent != Path(tempfile.gettempdir()).resolve() or not base.name.endswith(
                "-actant"
            ):
                raise RuntimeError("unknown local workspace root")
        expected = base.resolve() / sandbox_id
        if str(expected) != provider_id or expected.is_symlink():
            raise RuntimeError("provider ID belongs to another workspace")
        return expected

    async def attach_for_sandbox(
        self, spec: SandboxSpec, provider_id: str, *, sandbox_id: str
    ) -> Sandbox:
        root = self._recorded(spec, provider_id, sandbox_id)
        if not spec.services:
            return await self.attach(spec, provider_id)
        async with self._starting.setdefault(root, asyncio.Lock()):
            current = self._live.get(root)
            if current and current.cache_valid():
                return current
            # A registry lookup may be checking an old invocation or closing a
            # lease. A new host may only start under a new allocation claim.
            try:
                with _exclusive_host(root):
                    pass
            except FileNotFoundError:
                pass
            raise KeyError(provider_id)

    async def attach(self, spec: SandboxSpec, provider_id: str) -> Sandbox:
        root = Path(provider_id)
        try:
            mode = root.stat().st_mode
        except FileNotFoundError:
            raise KeyError(provider_id) from None
        if not stat.S_ISDIR(mode):
            raise RuntimeError("local workspace is no longer a directory")
        return await self._sandbox(spec, root)

    async def _sandbox(self, spec: SandboxSpec, root: Path) -> LocalSandbox:
        root = root.resolve()
        async with self._starting.setdefault(root, asyncio.Lock()):
            return await self._ensure_host(spec, root)

    async def _ensure_host(self, spec: SandboxSpec, root: Path) -> LocalSandbox:
        live = self._live.get(root)
        if live and live.host_process and live.host_process.returncode is None:
            return live
        if not spec.services:
            return LocalSandbox(root, spec.env, spec.scrub_env)
        endpoint, process = await start_host(spec, root)
        sandbox = LocalSandbox(
            root, spec.env, spec.scrub_env, endpoint=endpoint, host_process=process
        )
        self._live[root] = sandbox
        return sandbox
