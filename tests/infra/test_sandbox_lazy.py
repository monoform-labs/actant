"""A file of a lazy folder is downloaded when it is read. Mounted ones: ``test_sandbox_mounted``."""

from __future__ import annotations

import asyncio
import errno
import hashlib
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from actant.infra.sandbox.lazy import LazyFolder, Shown
from bucket import STORED, Bucket, stored


async def test_a_file_is_downloaded_once_by_the_first_to_open_it(
    tmp_path: Path, bucket: Bucket
) -> None:
    shown = Shown(files=stored(bucket), ahead=["photos/*"])
    folder = LazyFolder(shown, tmp_path, asyncio.get_running_loop())

    def opened(path: str) -> bytes:
        held = folder.open(path, os.O_RDONLY)
        data = folder.read(path, 1 << 20, 0, held)
        folder.release(path, held)
        return data

    # Readers wait on threads of their own, as FUSE's do: a download needs one of asyncio's.
    readers = ThreadPoolExecutor(8)

    async def read(path: str) -> bytes:
        return await asyncio.get_running_loop().run_in_executor(readers, opened, path)

    async def use() -> None:
        assert [*folder.readdir("/objects", 0)] == [".", "..", "chair", "table"]
        assert folder.getattr("/objects/chair/model.bin")["st_size"] == 300_000
        with pytest.raises(FileNotFoundError):
            folder.getattr("/objects/chair/other")
        model = STORED["objects/chair/model.bin"]
        same = ("/objects/chair/main.py", "/objects/table/same.py")
        together = [read("/objects/chair/model.bin") for _ in range(8)]
        assert await asyncio.gather(*together) == [model] * 8
        assert [await read(path) for path in same] == [b"chair"] * 2

        gone = hashlib.sha256(b"table").hexdigest()
        del bucket.objects[f"/{gone}"]
        with pytest.raises(OSError) as failed:
            await read("/objects/table/main.py")
        assert failed.value.errno == errno.EIO
        bucket.objects[f"/{gone}"] = b"table"  # a failure is not kept: the next read asks again
        assert await read("/objects/table/main.py") == b"table"

        bucket.broken = 2  # a broken connection is not an answer
        assert await read("/scene.py") == b"a = 1\n"

    await folder.serve(use())
    asked = [*map(len, [set(bucket.read), bucket.read])]
    assert asked == [6, 6]  # the model, a shared script, the table, the scene, both photos
