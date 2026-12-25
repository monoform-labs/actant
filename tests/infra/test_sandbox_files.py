"""Files moved between a sandbox's disk and storage it holds no key to."""

from __future__ import annotations

import asyncio
import hashlib
import os
import shutil
from collections.abc import AsyncIterator, Callable, Iterator
from io import BufferedReader
from pathlib import Path

import pytest

from actant.infra.sandbox import files, SandboxRunner, SandboxSpec
from actant.infra.sandbox.files import Changed, Download, Files, Listing, Upload
from actant.infra.sandbox.local import LocalSandboxProvider


class Bucket:
    """Objects by url path over plain HTTP, as a signed link reaches them."""

    def __init__(self) -> None:
        self.objects: dict[str, bytes] = {}
        self.url = ""

    async def serve(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        verb, path, _ = (await reader.readline()).decode().split()
        size, wanted = 0, slice(None)
        while (line := await reader.readline()) not in (b"\r\n", b""):
            name, _, value = line.decode().partition(":")
            if name.lower() == "content-length":
                size = int(value)
            elif name.lower() == "range":
                first, _, last = value.strip().removeprefix("bytes=").partition("-")
                wanted = slice(int(first), int(last) + 1)
        body, status = b"", "200 OK"
        if verb == "PUT":
            try:
                self.objects[path] = await reader.readexactly(size)
            except asyncio.IncompleteReadError:  # as storage does: cut short, it is nothing
                writer.close()
                return
        elif path in self.objects:
            body = self.objects[path][wanted]
        else:
            status = "403 Forbidden"
        tag = f'ETag: "{path}"\r\n'
        head = (
            f"HTTP/1.1 {status}\r\nContent-Length: {len(body)}\r\n{tag}Connection: close\r\n\r\n"
        )
        writer.write(head.encode() + body)
        await writer.drain()
        writer.close()


@pytest.fixture
async def bucket() -> AsyncIterator[Bucket]:
    made = Bucket()
    async with await asyncio.start_server(made.serve, "127.0.0.1", 0) as server:
        made.url = "http://127.0.0.1:%d" % server.sockets[0].getsockname()[1]
        yield made


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _upload(name: str, data: bytes, *urls: str, part_size: int = 1 << 30) -> Upload:
    return Upload(path=name, size=len(data), sha256=_sha(data), urls=[*urls], part_size=part_size)


def test_a_listing_leaves_out_folders_and_names_what_is_not_a_file(tmp_path: Path) -> None:
    for name in ("a.txt", "twins/art_1/b.txt", "twins/art_10/c.txt"):
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / name).write_text(name)
    os.symlink("/etc", tmp_path / "etc")
    listed = Files(str(tmp_path)).listing(exclude=["twins/art_1"])
    assert [(f.path, f.size, f.sha256) for f in listed.files] == [
        ("a.txt", 5, _sha(b"a.txt")),
        ("twins/art_10/c.txt", 18, _sha(b"twins/art_10/c.txt")),
    ]
    assert listed.skipped == ["etc"]


def test_a_listing_is_of_the_paths_asked_for_less_the_patterns_left_out(tmp_path: Path) -> None:
    for name in ("room/a/model.glb", "room/a/.cache/x", "room/b.py", "room/c.blend", "other"):
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / name).write_text(name)
    disk = Files(str(tmp_path))
    unkept = ["*/.cache", "*.blend"]
    assert [f.path for f in disk.listing(unkept).files] == [
        "other",
        "room/a/model.glb",
        "room/b.py",
    ]
    # one inside another is listed once
    listed = disk.listing(unkept, paths=["room/a", "room/a/model.glb", "room/b.py"])
    assert [f.path for f in listed.files] == ["room/a/model.glb", "room/b.py"]
    with pytest.raises(FileNotFoundError, match="nothing to list at .*gone"):
        disk.listing([], paths=["gone"])
    with pytest.raises(ValueError):
        disk.listing([], paths=["../outside"])


def test_a_file_written_again_at_the_same_size_and_time_is_read_again(tmp_path: Path) -> None:
    file, disk = tmp_path / "a", Files(str(tmp_path))
    file.write_bytes(b"one")
    before = disk.listing([]).files[0]
    file.write_bytes(b"two")
    os.utime(file, ns=(0, 0))
    first = disk.listing([]).files[0]
    file.write_bytes(b"six")
    os.utime(file, ns=(0, 0))
    assert [before.sha256, first.sha256, disk.listing([]).files[0].sha256] == [
        _sha(b"one"),
        _sha(b"two"),
        _sha(b"six"),
    ]


def test_a_restored_folder_is_read_again_only_where_it_changed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    twin = tmp_path / "old" / "twin"
    twin.mkdir(parents=True)
    for name in ("same", "edited", "deleted"):
        (twin / name).write_text(name)
    disk = Files(str(tmp_path / "old"))
    before = disk.listing([])
    disk.remember("twin")
    assert disk.listing([]) == before  # what it left there is not a file of the folder
    shutil.copytree(tmp_path / "old", tmp_path / "new")
    same = tmp_path / "new/twin/same"
    second = int(same.stat().st_mtime)
    os.utime(same, (second, second))  # as Modal's snapshots do
    (tmp_path / "new/twin/edited").write_text("another")
    (tmp_path / "new/twin/deleted").unlink()

    restored = Files(str(tmp_path / "new"))
    restored.recall("twin")
    read: list[str] = []
    digest = hashlib.file_digest

    def reading(file: BufferedReader, name: str) -> object:
        read.append(Path(file.name).name)
        return digest(file, name)

    monkeypatch.setattr(files.hashlib, "file_digest", reading)
    assert {f.path: f.sha256 for f in restored.listing([]).files} == {
        "twin/same": _sha(b"same"),
        "twin/edited": _sha(b"another"),
    }
    assert read == ["edited"]


async def test_files_go_out_and_come_back(tmp_path: Path, bucket: Bucket) -> None:
    out, back = tmp_path / "out", tmp_path / "back"
    data = {"empty": b"", "deep/er/b.bin": os.urandom(3_000_000)}
    for name, contents in data.items():
        (out / name).parent.mkdir(parents=True, exist_ok=True)
        (out / name).write_bytes(contents)
    back.mkdir()
    (back / "empty").write_bytes(b"an older one")
    await Files(str(out)).upload(
        [_upload(name, contents, f"{bucket.url}/{name}") for name, contents in data.items()]
    )
    await Files(str(back)).download(
        [
            Download(path=n, size=len(d), sha256=_sha(d), url=f"{bucket.url}/{n}")
            for n, d in data.items()
        ]
    )
    assert {name: (back / name).read_bytes() for name in data} == data
    assert not list(back.rglob(".fetch-*"))


async def test_a_large_file_goes_out_and_comes_back_in_parts(
    tmp_path: Path, bucket: Bucket, monkeypatch: pytest.MonkeyPatch
) -> None:
    data = os.urandom(2_500_000)
    (tmp_path / "big").write_bytes(data)
    urls = [f"{bucket.url}/{n}" for n in range(3)]
    tags = await Files(str(tmp_path)).upload([_upload("big", data, *urls, part_size=1_000_000)])
    assert tags == {"big": ['"/0"', '"/1"', '"/2"']}
    assert [len(bucket.objects[f"/{n}"]) for n in range(3)] == [1_000_000, 1_000_000, 500_000]
    bucket.objects["/whole"] = b"".join(bucket.objects[f"/{n}"] for n in range(3))
    monkeypatch.setattr(files, "PART", 700_000)
    whole = Download(path="back", size=len(data), sha256=_sha(data), url=f"{bucket.url}/whole")
    await Files(str(tmp_path)).download([whole])
    assert (tmp_path / "back").read_bytes() == data


@pytest.mark.parametrize("now", [b"twos", b"longer than it was", b"", None])
async def test_a_file_written_since_it_was_listed_is_left_out_of_what_is_saved(
    tmp_path: Path, bucket: Bucket, now: bytes | None
) -> None:
    (tmp_path / "b").write_bytes(b"same")
    if now is not None:
        (tmp_path / "a").write_bytes(now)
    wanted = [_upload(n, d, f"{bucket.url}/{n}") for n, d in (("a", b"ones"), ("b", b"same"))]
    assert await Files(str(tmp_path)).upload(wanted) == {"b": ['"/b"']}
    # or it would be there for good, under the digest of another
    assert bucket.objects == {"/b": b"same"}


async def test_a_large_file_written_since_it_was_listed_is_not_joined(
    tmp_path: Path, bucket: Bucket
) -> None:
    (tmp_path / "a").write_bytes(b"twos")
    parts = [f"{bucket.url}/{n}" for n in range(2)]
    assert await Files(str(tmp_path)).upload([_upload("a", b"ones", *parts, part_size=2)]) == {}


def test_a_folder_elsewhere_is_not_reached_through_a_symlink(tmp_path: Path) -> None:
    root, elsewhere = tmp_path / "root", tmp_path / "elsewhere"
    root.mkdir()
    elsewhere.mkdir()
    (elsewhere / "secret").write_text("x")
    os.symlink(elsewhere, root / "link")
    os.symlink(root, tmp_path / "way")  # the folder itself may be reached through one
    disk = Files(str(tmp_path / "way"))
    assert disk.listing([]).skipped == ["link"]
    with pytest.raises(ValueError, match="through a symlink"):
        disk.listing([], paths=["link/secret"])


def test_what_is_deleted_while_it_is_listed_is_left_out(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    for name in ("a", "b"):
        (tmp_path / name).write_text(name)
    walk = files._walk

    def deleting(path: Path, kept: Callable[[Path], bool]) -> Iterator[Path]:
        for found in walk(path, kept):
            if found.name == "a":
                found.unlink(missing_ok=True)
            yield found

    monkeypatch.setattr(files, "_walk", deleting)
    assert [f.path for f in Files(str(tmp_path)).listing([]).files] == ["b"]


async def test_a_download_with_other_contents_leaves_what_was_there(
    tmp_path: Path, bucket: Bucket
) -> None:
    (tmp_path / "a").write_bytes(b"mine")
    bucket.objects["/a"] = b"damaged"
    with pytest.raises(Changed):
        await Files(str(tmp_path)).download(
            [Download(path="a", size=7, sha256=_sha(b"whole"), url=f"{bucket.url}/a")]
        )
    assert (tmp_path / "a").read_bytes() == b"mine"


async def test_a_refusal_does_not_print_the_link(tmp_path: Path, bucket: Bucket) -> None:
    wanted = Download(path="a", size=1, sha256=_sha(b""), url=f"{bucket.url}/a?Signature=secret")
    with pytest.raises(RuntimeError, match="a: storage answered 403") as refused:
        await Files(str(tmp_path)).download([wanted])
    assert "secret" not in str(refused.value)


@pytest.mark.parametrize("name", ["../a", "/etc/passwd", "a/../../b", ""])
async def test_nothing_is_written_outside_the_folder(tmp_path: Path, name: str) -> None:
    with pytest.raises(ValueError, match="not a path inside"):
        await Files(str(tmp_path)).download(
            [Download(path=name, size=1, sha256="", url="http://x")]
        )


async def test_a_sandbox_serves_it(tmp_path: Path) -> None:
    spec = SandboxSpec(mount=str(tmp_path), services={"files": "actant.infra.sandbox.files:Files"})
    sandbox = await LocalSandboxProvider().open(spec, sandbox_id="t1")
    try:
        await sandbox.write("a.txt", b"hello")
        root = next(tmp_path.rglob("a.txt")).parent
        async with SandboxRunner("files", {"root": str(root)}) as runner:
            reply = await runner.call("listing", {"exclude": []}, key="t1", sandbox=sandbox)
        listed = Listing.model_validate_json(reply.text)
        assert _sha(b"hello") in [f.sha256 for f in listed.files]
    finally:
        await sandbox.close()
