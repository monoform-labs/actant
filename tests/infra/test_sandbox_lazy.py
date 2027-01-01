"""A folder whose files are downloaded when they are read. Mounting one takes Linux and root:
``sudo .venv/bin/python -m pytest tests/infra/test_sandbox_lazy.py``, with ``fuse3`` installed."""

from __future__ import annotations

import asyncio
import errno
import hashlib
import os
import subprocess
import sys
from collections.abc import AsyncIterator
from pathlib import Path

import pytest

from actant.infra.sandbox import lazy
from actant.infra.sandbox.files import Download, Files
from actant.infra.sandbox.lazy import LazyFiles, LazyFolder, Shown
from bucket import Bucket

STORED = {
    "scene.py": b"a = 1\n",
    "objects/chair/main.py": b"chair",
    "objects/chair/model.bin": b"m" * 300_000,
    "objects/table/main.py": b"table",
    "objects/table/same.py": b"chair",
    "photos/0.jpg": b"zero",
    "photos/1.jpg": b"one",
    "empty": b"",
}

mounts = pytest.mark.skipif(
    sys.platform != "linux" or os.geteuid() != 0 or not os.path.exists("/dev/fuse"),
    reason="mounting takes Linux and root",
)


def _stored(bucket: Bucket) -> list[Download]:
    files: list[Download] = []
    for path, data in STORED.items():
        digest = hashlib.sha256(data).hexdigest()
        bucket.objects[f"/{digest}"] = data
        url = f"{bucket.url}/{digest}"
        files.append(Download(path=path, size=len(data), sha256=digest, url=url))
    return files


async def test_a_file_is_downloaded_once_by_the_first_to_open_it(
    tmp_path: Path, bucket: Bucket
) -> None:
    shown = Shown(files=_stored(bucket), ahead=["photos/*"])
    folder = LazyFolder(shown, tmp_path, asyncio.get_running_loop())

    def read(path: str) -> bytes:
        held = folder.open(path, os.O_RDONLY)
        data = folder.read(path, 1 << 20, 0, held)
        folder.release(path, held)
        return data

    async def use() -> None:
        assert [*folder.readdir("/objects", 0)] == [".", "..", "chair", "table"]
        assert folder.getattr("/objects/chair/model.bin")["st_size"] == 300_000
        with pytest.raises(FileNotFoundError):
            folder.getattr("/objects/chair/other")
        model = STORED["objects/chair/model.bin"]
        same = ("/objects/chair/main.py", "/objects/table/same.py")
        together = [asyncio.to_thread(read, "/objects/chair/model.bin") for _ in range(8)]
        assert await asyncio.gather(*together) == [model] * 8
        assert [await asyncio.to_thread(read, path) for path in same] == [b"chair"] * 2

        gone = hashlib.sha256(b"table").hexdigest()
        del bucket.objects[f"/{gone}"]
        with pytest.raises(OSError) as failed:
            await asyncio.to_thread(read, "/objects/table/main.py")
        assert failed.value.errno == errno.EIO
        bucket.objects[f"/{gone}"] = b"table"  # a failure is not kept: the next read asks again
        assert await asyncio.to_thread(read, "/objects/table/main.py") == b"table"

        bucket.broken = 2  # a broken connection is not an answer
        assert await asyncio.to_thread(read, "/scene.py") == b"a = 1\n"

    await folder.serve(use())
    asked = [*map(len, [set(bucket.read), bucket.read])]
    assert asked == [6, 6]  # the model, a shared script, the table, the scene, both photos


EDITS = {
    "nothing": "true",
    "write": "echo b > scene.py; printf more >> objects/chair/main.py; echo new > new.py",
    "delete": "rm photos/0.jpg; rm -r objects/table",
    "delete and write again": "rm -r objects; mkdir -p objects/chair; echo x > objects/chair/new",
    "rename": "mv scene.py other.py; mv objects/chair objects/stool; mv photos pictures",
    "rename over": "echo x > part; mv part scene.py; mv photos/0.jpg photos/1.jpg",
    "copy": "cp -r objects/chair objects/copy; ln -s ../scene.py objects/link",
    "mode alone": "chmod 600 scene.py; touch photos/1.jpg",
    "in place": "printf X | dd of=objects/chair/model.bin bs=1 seek=7 conv=notrunc",
    "empty the folder": "rm -rf ./* ",
}


@pytest.fixture
async def disk(
    tmp_path: Path, bucket: Bucket, monkeypatch: pytest.MonkeyPatch
) -> AsyncIterator[LazyFiles]:
    monkeypatch.setattr(lazy, "LAYERS", tmp_path / "layers")
    (tmp_path / "disk").mkdir()
    made = LazyFiles(str(tmp_path / "disk"))
    await made.show("twins/a", _stored(bucket), [])
    yield made
    for at in ("disk/twins/a", "layers/twins%2Fa/below"):
        subprocess.run(["umount", "--lazy", str(tmp_path / at)], check=False)


@mounts
async def test_showing_and_listing_a_folder_downloads_nothing(
    disk: LazyFiles, bucket: Bucket, tmp_path: Path
) -> None:
    listed = await asyncio.to_thread(disk.listing, [])
    assert {f.path: f.size for f in listed.files} == {
        f"twins/a/{path}": len(data) for path, data in STORED.items()
    }
    assert bucket.read == []
    at = tmp_path / "disk/twins/a"
    assert await asyncio.to_thread((at / "photos/0.jpg").read_bytes) == b"zero"
    assert await asyncio.to_thread((at / "photos/0.jpg").read_bytes) == b"zero"
    assert len(bucket.read) == 1


@mounts
@pytest.mark.parametrize("edit", EDITS)
async def test_a_changed_folder_is_listed_as_one_that_was_downloaded(
    disk: LazyFiles, bucket: Bucket, tmp_path: Path, edit: str
) -> None:
    plain = Files(str(tmp_path / "plain"))
    (tmp_path / "plain").mkdir()
    await plain.show("twins/a", _stored(bucket), [])

    async def after(files: Files, root: str) -> object:
        argv = ["sh", "-ec", EDITS[edit]]
        await asyncio.to_thread(subprocess.run, argv, cwd=tmp_path / root, check=True)
        return await asyncio.to_thread(files.listing, [])

    assert await after(disk, "disk/twins/a") == await after(plain, "plain/twins/a")


@mounts
async def test_a_folder_shown_again_is_what_is_stored(
    disk: LazyFiles, bucket: Bucket, tmp_path: Path
) -> None:
    at = tmp_path / "disk/twins/a"
    await asyncio.to_thread((at / "scene.py").write_bytes, b"mine")
    await disk.show("twins/a", _stored(bucket)[:2], ["scene.py"])
    assert await asyncio.to_thread((at / "scene.py").read_bytes) == b"a = 1\n"
    assert sorted(path.name for path in at.iterdir()) == ["objects", "scene.py"]
