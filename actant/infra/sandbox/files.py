"""Files between a sandbox's disk and object storage, over links the app signed.

A service (``SandboxSpec.services``): the app keeps the bucket's keys and
decides what is kept where, and the sandbox is given only links to single objects. It may be
let out to that one host (``SandboxSpec.hosts``) and no other.
"""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import json
import logging
import os
import stat
import tempfile
from collections.abc import AsyncIterator, Callable, Coroutine, Iterable, Iterator
from fnmatch import fnmatchcase
from pathlib import Path
from typing import TypeVar

import httpx
from pydantic import BaseModel

#: Files, or parts of large ones, moved at once. 128 is no faster: one core is then full.
CONCURRENCY = 64
#: What a large object is fetched in.
PART = 64 << 20
CHUNK = 1 << 20
#: Between two bytes of a transfer, not for the whole of one.
STALLED_S = 60.0
#: The file a folder's digests are left in for its snapshot; never listed.
INDEX = ".digests.json"

T = TypeVar("T")


class DiskFile(BaseModel):
    """A file on the sandbox's disk; ``path`` is relative to the folder it was listed in."""

    path: str
    size: int
    sha256: str


class Listing(BaseModel):
    files: list[DiskFile]
    #: What is there and is not a plain file: symlinks, sockets, devices.
    skipped: list[str]


class Upload(DiskFile):
    """A file sent as it was listed. More than one of ``urls`` is a multipart upload's parts,
    in order, each ``part_size`` bytes but the last."""

    urls: list[str]
    part_size: int


class Download(DiskFile):
    url: str


class Changed(Exception):
    """A file is not the one that was asked for."""


class Files:
    """``root`` holds every path given and returned."""

    def __init__(self, root: str) -> None:
        self._root = Path(root).resolve()
        #: Each file's digest, with what changes when it is written: it is read again only then.
        self._digests: dict[Path, tuple[tuple[int, int, int], str]] = {}
        # it logs every url it asks for, and these are credentials
        logging.getLogger("httpx").setLevel(logging.WARNING)

    def listing(self, exclude: list[str], paths: list[str] | None = None) -> Listing:
        """Every file, or those at ``paths`` and in the folders there. A pattern of ``exclude``
        leaves out what it matches and all inside it; its ``*`` spans folders. One deleted
        meanwhile is not there; a path asked for that is not there raises."""
        files: list[DiskFile] = []
        skipped: list[str] = []
        starts = [self._root] if paths is None else [self._inside(path) for path in paths]
        if missing := [str(path) for path in starts if not os.path.lexists(path)]:
            raise FileNotFoundError(f"nothing to list at {', '.join(missing)}")

        def kept(path: Path) -> bool:
            name = path.relative_to(self._root).as_posix()
            return path.name != INDEX and not any(
                fnmatchcase(name, pattern) for pattern in exclude
            )

        for path in dict.fromkeys(found for start in starts for found in _walk(start, kept)):
            name = path.relative_to(self._root).as_posix()
            with contextlib.suppress(FileNotFoundError):
                found = path.lstat()
                if stat.S_ISREG(found.st_mode):
                    digest = self._digest(path, found)
                    files.append(DiskFile(path=name, size=found.st_size, sha256=digest))
                else:
                    skipped.append(name)
        return Listing(files=files, skipped=skipped)

    async def upload(self, files: list[Upload]) -> dict[str, list[str]]:
        """Each file's ETags, one for each of its urls. One written or deleted since it was
        listed is left out: a whole file is then not stored, its parts not to be joined."""
        async with transfers() as made:
            tags = await _all(self._sent(made, file) for file in files)
        return {file.path: found for file, found in zip(files, tags, strict=True) if found}

    async def download(self, files: list[Download]) -> None:
        """Each file put in place whole, once its contents are the ones asked for."""
        async with transfers() as made:
            await _all(self.fetch(made, file) for file in files)

    async def show(self, folder: str, files: list[Download], ahead: list[str]) -> None:
        """``files``, all in ``folder`` and with paths relative to it, there to be read. Here that
        is to download them; ``actant.infra.sandbox.lazy.LazyFiles`` leaves it until they are
        read, but for those that match ``ahead``."""
        self._inside(folder)
        await self.download(
            [file.model_copy(update={"path": f"{folder}/{file.path}"}) for file in files]
        )

    def remember(self, folder: str) -> None:
        """Leave the digests known of the folder's files in it (``INDEX``), for a snapshot of
        it to carry. Nothing may be writing there until that is taken."""
        root = self._inside(folder)
        known: dict[str, tuple[int, int, str]] = {}
        for path, (written, digest) in self._digests.items():
            if path.is_relative_to(root) and os.path.lexists(path):
                found = path.lstat()
                if _written(found) == written:
                    known[path.relative_to(root).as_posix()] = (*_kept(found), digest)
        (root / INDEX).write_text(json.dumps(known))

    def recall(self, folder: str) -> None:
        """Take the digests a restored folder carries, before anything is written there:
        reading it whole only to learn what is in it would undo what a snapshot saves."""
        root = self._inside(folder)
        for name, (size, modified, digest) in json.loads((root / INDEX).read_text()).items():
            path = self._inside(f"{folder}/{name}")
            if os.path.lexists(path):
                found = path.lstat()
                if _kept(found) == (size, modified):
                    self._digests[path] = _written(found), digest

    def _digest(self, path: Path, found: os.stat_result) -> str:
        written = _written(found)
        known = self._digests.get(path)
        if known is None or known[0] != written:
            with path.open("rb") as file:
                known = written, hashlib.file_digest(file, "sha256").hexdigest()
            self._digests[path] = known
        return known[1]

    async def _sent(self, transfers: Transfers, file: Upload) -> list[str] | None:
        try:
            return await self._send(transfers, file)
        except (Changed, FileNotFoundError):
            return None

    async def _send(self, transfers: Transfers, file: Upload) -> list[str]:
        path = self._inside(file.path)
        if len(file.urls) == 1:
            return [await transfers.put(file.urls[0], path, _whole(path, file), file.size)]
        starts = [number * file.part_size for number in range(len(file.urls))]
        tags = await _all(
            transfers.put(url, path, _read(path, start, size), size)
            for url, start in zip(file.urls, starts, strict=True)
            for size in [min(file.part_size, file.size - start)]
        )
        if await asyncio.to_thread(self._digest, path, path.lstat()) != file.sha256:
            raise Changed(f"{file.path} was written while it was being saved")
        return tags

    async def fetch(self, transfers: Transfers, file: Download) -> None:
        """One file put in place whole, over ``transfers`` its caller holds open."""
        path = self._inside(file.path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=path.parent, prefix=".fetch-") as aside:
            whole = Path(aside) / path.name
            whole.touch()
            await _all(
                transfers.get(file.url, whole, start, min(PART, file.size - start))
                for start in range(0, file.size, PART)
            )
            if await asyncio.to_thread(self._digest, whole, whole.lstat()) != file.sha256:
                raise Changed(f"{file.path} is stored with other contents than its digest")
            whole.replace(path)

    def _inside(self, name: str) -> Path:
        if not name or name.startswith("/") or ".." in name.split("/"):
            raise ValueError(f"not a path inside the folder: {name!r}")
        path = self._root / name
        # a symlink itself is never followed, but a folder on the way to it would be
        if not path.parent.resolve().is_relative_to(self._root):
            raise ValueError(f"not a path inside the folder: {name!r} is through a symlink")
        return path


class Transfers:
    """Parts of files, one at a time on each client however many files they are of."""

    def __init__(self, clients: Iterable[httpx.AsyncClient]) -> None:
        self._free: asyncio.Queue[httpx.AsyncClient] = asyncio.Queue()
        for client in clients:
            self._free.put_nowait(client)

    @contextlib.asynccontextmanager
    async def _client(self) -> AsyncIterator[httpx.AsyncClient]:
        client = await self._free.get()
        try:
            yield client
        finally:
            self._free.put_nowait(client)

    async def put(self, url: str, path: Path, content: AsyncIterator[bytes], size: int) -> str:
        """``content``, ``size`` bytes of ``path``; its ETag."""
        async with self._client() as client:
            headers = {"Content-Length": str(size)}
            reply = await client.put(url, content=content, headers=headers)
            _check(reply, path)
            return reply.headers["ETag"]

    async def get(self, url: str, path: Path, start: int, size: int) -> None:
        """Those bytes of the object, written at the same place in ``path``."""
        headers = {"Range": f"bytes={start}-{start + size - 1}"}
        async with self._client() as client, client.stream("GET", url, headers=headers) as reply:
            _check(reply, path)
            with path.open("r+b") as out:
                out.seek(start)
                async for chunk in reply.aiter_raw(CHUNK):
                    await asyncio.to_thread(out.write, chunk)


def _written(found: os.stat_result) -> tuple[int, int, int]:
    return found.st_size, found.st_mtime_ns, found.st_ctime_ns


def _kept(found: os.stat_result) -> tuple[int, int]:
    """What a snapshot keeps of that: Modal's times are whole seconds."""
    return found.st_size, int(found.st_mtime)


@contextlib.asynccontextmanager
async def transfers(stalled_s: float = STALLED_S) -> AsyncIterator[Transfers]:
    """A client per connection: one that pools them looks through them all at each request, which
    for thousands of small files takes longer than the files do."""
    verify = httpx.create_ssl_context(trust_env=False)
    one = httpx.Limits(max_connections=1, max_keepalive_connections=1)
    async with contextlib.AsyncExitStack() as stack:
        yield Transfers(
            [
                await stack.enter_async_context(
                    httpx.AsyncClient(
                        verify=verify,
                        trust_env=False,
                        limits=one,
                        timeout=stalled_s,
                    )
                )
                for _ in range(CONCURRENCY)
            ]
        )


def _walk(path: Path, kept: Callable[[Path], bool]) -> Iterator[Path]:
    """``path``, or what is under it when it is a folder. A symlink is never followed."""
    if not kept(path):
        return
    if path.is_dir() and not path.is_symlink():
        entries: list[Path] = []
        with contextlib.suppress(FileNotFoundError):  # deleted meanwhile
            entries = sorted(path.iterdir())
        for entry in entries:
            yield from _walk(entry, kept)
    else:
        yield path


async def _read(path: Path, start: int, size: int) -> AsyncIterator[bytes]:
    with path.open("rb") as file:
        file.seek(start)
        while size and (chunk := await asyncio.to_thread(file.read, min(CHUNK, size))):
            size -= len(chunk)
            yield chunk
    if size:
        raise Changed(f"{path.name} is shorter than it was")


async def _whole(path: Path, file: DiskFile) -> AsyncIterator[bytes]:
    """All of ``path``, its last bytes held back until all are known to be the ones listed: a
    request cut short stores nothing, so no other bytes are ever under this digest."""
    digest, held = hashlib.sha256(), b""
    async for chunk in _read(path, 0, file.size):
        if held:
            yield held
        digest.update(chunk)
        held = chunk
    if digest.hexdigest() != file.sha256:
        raise Changed(f"{file.path} was written while it was being saved")
    if held:
        yield held


async def _all(work: Iterable[Coroutine[object, object, T]]) -> list[T]:
    """The first to fail stops the rest."""
    try:
        async with asyncio.TaskGroup() as group:
            tasks = [group.create_task(one) for one in work]
    except ExceptionGroup as failed:  # the reason itself, which the caller is shown
        raise failed.exceptions[0] from None
    return [task.result() for task in tasks]


def _check(reply: httpx.Response, path: Path) -> None:
    """Without the url, which is a credential: ``raise_for_status`` would print it."""
    if not reply.is_success:
        raise RuntimeError(f"{path.name}: storage answered {reply.status_code}")
