"""A folder whose files are downloaded when they are read, as programs see it. With ``fuse3``:
``sudo .venv/bin/python -m pytest tests/infra/test_sandbox_mounted.py``."""

from __future__ import annotations

import asyncio
import os
import subprocess
import sys
from collections.abc import AsyncIterator
from pathlib import Path

import pytest

from actant.infra.sandbox import lazy
from actant.infra.sandbox.files import Files
from actant.infra.sandbox.lazy import LazyFiles
from bucket import STORED, Bucket, stored

if sys.platform != "linux" or os.geteuid() != 0:
    pytest.skip("mounting a folder takes Linux and root", allow_module_level=True)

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
    await made.show("twins/a", stored(bucket), [])
    yield made
    for at in ("disk/twins/a", "layers/twins%2Fa/below"):
        subprocess.run(["umount", "--lazy", str(tmp_path / at)], check=False)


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


@pytest.mark.parametrize("edit", EDITS)
async def test_a_changed_folder_is_listed_as_one_that_was_downloaded(
    disk: LazyFiles, bucket: Bucket, tmp_path: Path, edit: str
) -> None:
    plain = Files(str(tmp_path / "plain"))
    (tmp_path / "plain").mkdir()
    await plain.show("twins/a", stored(bucket), [])

    async def after(files: Files, root: str) -> object:
        argv = ["sh", "-ec", EDITS[edit]]
        await asyncio.to_thread(subprocess.run, argv, cwd=tmp_path / root, check=True)
        return await asyncio.to_thread(files.listing, [])

    assert await after(disk, "disk/twins/a") == await after(plain, "plain/twins/a")


async def test_a_folder_shown_again_is_what_isstored(
    disk: LazyFiles, bucket: Bucket, tmp_path: Path
) -> None:
    at = tmp_path / "disk/twins/a"
    await asyncio.to_thread((at / "scene.py").write_bytes, b"mine")
    await disk.show("twins/a", stored(bucket)[:2], ["scene.py"])
    assert await asyncio.to_thread((at / "scene.py").read_bytes) == b"a = 1\n"
    assert sorted(path.name for path in at.iterdir()) == ["objects", "scene.py"]
