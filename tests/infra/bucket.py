"""Object storage as a signed link reaches it, for the tests of what moves files."""

from __future__ import annotations

import asyncio
import hashlib

from actant.infra.sandbox.files import Download


class Bucket:
    """Objects by url path over plain HTTP, as a signed link reaches them."""

    def __init__(self) -> None:
        self.objects: dict[str, bytes] = {}
        self.url = ""
        #: The path of each GET answered, in order.
        self.read: list[str] = []
        #: How many more GETs are cut off before they are answered.
        self.broken = 0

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
        elif self.broken:
            self.broken -= 1
            writer.close()
            return
        elif path in self.objects:
            body = self.objects[path][wanted]
            self.read.append(path)
        else:
            status = "403 Forbidden"
        tag = f'ETag: "{path}"\r\n'
        head = (
            f"HTTP/1.1 {status}\r\nContent-Length: {len(body)}\r\n{tag}Connection: close\r\n\r\n"
        )
        writer.write(head.encode() + body)
        await writer.drain()
        writer.close()


#: A folder in it.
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


def stored(bucket: Bucket) -> list[Download]:
    files: list[Download] = []
    for path, data in STORED.items():
        digest = hashlib.sha256(data).hexdigest()
        bucket.objects[f"/{digest}"] = data
        url = f"{bucket.url}/{digest}"
        files.append(Download(path=path, size=len(data), sha256=digest, url=url))
    return files
