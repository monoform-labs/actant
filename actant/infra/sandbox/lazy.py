"""Folders whose files are downloaded when they are first read.

:class:`LazyFiles` is the file service of a sandbox that can mount (``SandboxSpec.vm``). A folder
it shows is two layers that read as one: the files as they are stored, below, and what has been
written since, above, on the sandbox's own disk. The kernel (overlayfs) joins them, so anything
that reads and writes files works there, and a listing knows what has not changed without
reading it.

The lower layer is a FUSE file system this module serves from a process of its own. The image
needs ``fuse3``, and actant's ``lazy`` extra.
"""

from __future__ import annotations

import asyncio
import contextlib
import errno
import os
import shutil
import stat
import subprocess
import sys
import time
from collections.abc import Coroutine, Iterable
from fnmatch import fnmatchcase
from pathlib import Path
from typing import Any
from urllib.parse import quote

import httpx
from pydantic import BaseModel

from actant.infra.sandbox.files import Download, Files, Transfers, transfers

#: Where each folder's layers are kept: outside the folders listed.
LAYERS = Path("/var/lib/actant-lazy")
#: Downloads at once of what is fetched ahead: the connections left are for what is read.
AHEAD = 48
#: Between two bytes of a download. A program is waiting for it, so less than for a whole folder.
STALLED_S = 10.0
#: How often a file is asked for when the connection breaks. An answer from storage is final.
TRIES = 3
READY = b"ready\n"


class Shown(BaseModel):
    """What the lower layer serves: each ``path`` relative to the folder."""

    files: list[Download]
    #: Patterns of the files to fetch at once, before they are read.
    ahead: list[str]


class LazyFiles(Files):
    """:class:`Files` whose ``show`` downloads nothing but what is read, and ``ahead``."""

    def __init__(self, root: str) -> None:
        super().__init__(root)
        self._shown: dict[Path, _Layers] = {}

    async def show(self, folder: str, files: list[Download], ahead: list[str]) -> None:
        at = self._inside(folder)
        if at in self._shown:
            await asyncio.to_thread(self._shown.pop(at).remove)
        layers = _Layers(at, LAYERS / quote(folder, safe=""), files)
        await asyncio.to_thread(layers.mount, ahead)
        self._shown[at] = layers

    def _digest(self, path: Path, found: os.stat_result) -> str:
        for at, layers in self._shown.items():
            if path.is_relative_to(at) and not layers.written(path):
                return layers.stored[path]
        return super()._digest(path, found)


class _Layers:
    """One shown folder, ``at``, and the two it is made of."""

    def __init__(self, at: Path, kept: Path, files: list[Download]) -> None:
        self._at, self._kept, self._files = at, kept, files
        self._below, self._above, self._work = (kept / name for name in ("below", "above", "work"))
        self._server: subprocess.Popen[bytes] | None = None
        #: The digest of each file as it is stored.
        self.stored = {at / file.path: file.sha256 for file in files}

    def written(self, path: Path) -> bool:
        return os.path.lexists(self._above / path.relative_to(self._at))

    def mount(self, ahead: list[str]) -> None:
        shutil.rmtree(self._kept, ignore_errors=True)
        for folder in (self._at, self._below, self._above, self._work):
            folder.mkdir(parents=True, exist_ok=True)
        serve = [sys.executable, "-m", __name__, str(self._below), str(self._kept / "fetched")]
        with (self._kept / "log").open("wb") as log:
            server = subprocess.Popen(
                serve, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=log
            )
        assert server.stdin is not None and server.stdout is not None
        # the links are credentials: handed over, never on the disk or the command line
        server.stdin.write(Shown(files=self._files, ahead=ahead).model_dump_json().encode())
        server.stdin.close()
        if server.stdout.readline() != READY:
            server.wait()
            raise RuntimeError(f"{self._at} was not shown: {self._log()}")
        self._server = server
        # A renamed folder and a changed mode are copied whole: a file is above or it is not.
        layers = f"lowerdir={self._below},upperdir={self._above},workdir={self._work}"
        options = f"{layers},redirect_dir=off,metacopy=off,index=off"
        _run("mount", "-t", "overlay", "overlay", "-o", options, str(self._at))

    def remove(self) -> None:
        """The folder is then empty. One still in use goes once it is not."""
        _run("umount", "--lazy", str(self._at))
        _run("umount", "--lazy", str(self._below))
        assert self._server is not None
        self._server.wait()
        shutil.rmtree(self._kept)

    def _log(self) -> str:
        return (self._kept / "log").read_text(errors="replace")[-2000:]


class LazyFolder:
    """The lower layer, as ``mfusepy`` asks for it: names and sizes are known from the start, and a
    file's contents are fetched whole, once, by the first to open it. Read-only."""

    use_ns = True

    def __init__(self, shown: Shown, fetched: Path, loop: asyncio.AbstractEventLoop) -> None:
        self._files = {f"/{file.path}": file for file in shown.files}
        self._ahead = [
            file for file in shown.files if any(fnmatchcase(file.path, p) for p in shown.ahead)
        ]
        self._folders: dict[str, set[str]] = {"/": set()}
        for path in self._files:
            while path != "/":
                parent, name = os.path.split(path)
                self._folders.setdefault(parent, set()).add(name)
                path = parent
        self._fetched, self._loop, self._began = fetched, loop, time.time_ns()
        self._store = Files(str(fetched))
        #: By digest: two paths of the same contents are one download.
        self._fetching: dict[str, asyncio.Task[None]] = {}
        self._transfers: Transfers | None = None

    async def serve(self, mounted: Coroutine[Any, Any, object]) -> None:
        """Fetch what is asked for until ``mounted``, which runs the file system, ends."""
        self._fetched.mkdir(parents=True, exist_ok=True)
        async with transfers(STALLED_S) as self._transfers:
            ahead = asyncio.create_task(self._fetch_ahead())
            try:
                await mounted
            finally:
                ahead.cancel()

    async def _fetch_ahead(self) -> None:
        gate = asyncio.Semaphore(AHEAD)

        async def one(file: Download) -> None:
            async with gate:
                with contextlib.suppress(Exception):  # whoever reads it asks again, and is told
                    await self._fetch(file)

        await asyncio.gather(*(one(file) for file in self._ahead))

    async def _fetch(self, file: Download) -> None:
        task = self._fetching.get(file.sha256)
        if task is None:
            task = self._fetching[file.sha256] = asyncio.create_task(self._download(file))
        try:
            await asyncio.shield(task)
        except Exception as error:
            self._fetching.pop(file.sha256, None)
            _say(file, error)
            raise

    async def _download(self, file: Download) -> None:
        assert self._transfers is not None
        held = file.model_copy(update={"path": file.sha256})
        for _ in range(TRIES - 1):
            try:
                return await self._store.fetch(self._transfers, held)
            except httpx.TransportError as broken:
                _say(file, broken)
        await self._store.fetch(self._transfers, held)

    # What mfusepy calls, each from a thread of its own.

    def init(self, path: str) -> None:
        sys.stdout.buffer.write(READY)
        sys.stdout.buffer.flush()

    def getattr(self, path: str, fh: int | None = None) -> dict[str, int]:
        if path in self._folders:
            return {"st_mode": stat.S_IFDIR | 0o755, "st_nlink": 2, "st_mtime": self._began}
        file = self._file(path)
        mode = stat.S_IFREG | 0o644
        return {
            "st_mode": mode,
            "st_nlink": 1,
            "st_size": file.size,
            "st_mtime": self._began,
        }

    def readdir(self, path: str, fh: int) -> Iterable[str]:
        return [".", "..", *sorted(self._folders[path])]

    def open(self, path: str, flags: int) -> int:
        file = self._file(path)
        try:
            asyncio.run_coroutine_threadsafe(self._fetch(file), self._loop).result()
        except Exception as error:
            raise OSError(errno.EIO, f"{path} was not downloaded") from error
        return os.open(self._fetched / file.sha256, os.O_RDONLY)

    def read(self, path: str, size: int, offset: int, fh: int) -> bytes:
        return os.pread(fh, size, offset)

    def release(self, path: str, fh: int) -> int:
        os.close(fh)
        return 0

    def _file(self, path: str) -> Download:
        if path not in self._files:
            raise OSError(errno.ENOENT, path)
        return self._files[path]


def _say(file: Download, error: Exception) -> None:
    print(f"{file.path}: {type(error).__name__} {error}", file=sys.stderr, flush=True)


def _run(*argv: str) -> None:
    done = subprocess.run(argv, capture_output=True, text=True, check=False)
    if done.returncode != 0:
        raise RuntimeError(f"{' '.join(argv[:2])} failed: {done.stderr.strip()}")


async def _serve(at: str, fetched: str) -> None:
    from mfusepy import FUSE  # loads libfuse, which only the sandbox has

    shown = Shown.model_validate_json(sys.stdin.buffer.read())
    folder = LazyFolder(shown, Path(fetched), asyncio.get_running_loop())
    mount = asyncio.to_thread(
        FUSE, folder, at, foreground=True, ro=True, allow_other=True, kernel_cache=True
    )
    await folder.serve(mount)


if __name__ == "__main__":
    asyncio.run(_serve(sys.argv[1], sys.argv[2]))
