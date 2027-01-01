"""The file tools' half inside the sandbox, run in the caller's folder as its own user::

    python -P -m actant.tools.files.inside read <path> <first line> <lines>
    python -P -m actant.tools.files.inside edit <file of changes>
    python -P -m actant.tools.files.inside place <staged file> <path>

Prints one :class:`CallResponse`, so only bounded output reaches the worker.
"""

from __future__ import annotations

import base64
import sys
from pathlib import Path

from actant.infra.assets import READ_IMAGE_BYTES, fit_image
from actant.infra.sandbox.protocol import CallResponse, Image, InlineSource
from actant.tools.files.changes import CHANGES, Refused, apply, within

#: The most of a file's text one read returns, in bytes.
MAX_BYTES = 40_000


def read(name: str, first: str, lines: str) -> CallResponse:
    path, text = Path(name), b""
    with path.open("rb") as file:
        if b"\0" in file.read(8192):
            return _picture(path)
        file.seek(0)
        for _ in range(int(first) - 1):
            file.readline()
        for _ in range(int(lines)):
            text += file.readline(MAX_BYTES - len(text))
            if len(text) == MAX_BYTES:
                break
        more = bool(file.read(1))
    shown = text.decode(errors="replace")
    line = int(first) + text.count(b"\n")
    if more and text.endswith(b"\n"):
        shown += f"[more follows, from line {line}]"
    elif more:
        shown += f"\n[cut within line {line}: a read returns {MAX_BYTES} bytes at most]"
    return CallResponse(text=shown or f"[nothing from line {first} on]")


def _picture(path: Path) -> CallResponse:
    from PIL import UnidentifiedImageError

    if path.stat().st_size > READ_IMAGE_BYTES:
        raise Refused(f"{path} is a large binary file: look at it with a command")
    try:
        data, media_type = fit_image(path.read_bytes())
    except UnidentifiedImageError as error:
        raise Refused(f"{path} is a binary file: look at it with a command") from error
    source = InlineSource(data_b64=base64.b64encode(data).decode())
    return CallResponse(images=[Image(name=str(path), media_type=media_type, source=source)])


def edit(staged: str) -> CallResponse:
    changes = CHANGES.validate_json(_taken(staged))
    return CallResponse(text=apply(changes, within(Path.cwd())).text())


def place(staged: str, path: str) -> CallResponse:
    data = _taken(staged)
    found = within(Path.cwd())(path)
    found.parent.mkdir(parents=True, exist_ok=True)
    found.write_bytes(data)
    return CallResponse(text=path)


def _taken(staged: str) -> bytes:
    """What the worker left for this command."""
    path = Path(staged)
    data = path.read_bytes()
    path.unlink()
    return data


def main(command: str, *args: str) -> None:
    commands = {"read": read, "edit": edit, "place": place}
    try:
        response = commands[command](*args)
    except (Refused, OSError) as error:
        response = CallResponse(error=str(error))
    print(response.model_dump_json())


if __name__ == "__main__":
    main(*sys.argv[1:])
