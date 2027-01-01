"""Changes to text files, and the one function that makes them on this machine's disk.

Every edit format becomes a list of these. :func:`apply` makes the list, all or none, and returns
what the files held before: what an app runs after an edit, or to take it back, is code around it.
"""

from __future__ import annotations

import difflib
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Literal, TypeAlias

from pydantic import BaseModel, ConfigDict, Field, TypeAdapter

#: The largest file that is changed by an edit, in bytes.
MAX_EDIT_BYTES = 1_000_000


class Refused(ValueError):
    """Why a change cannot be made, said to the model. No file was changed."""


class _Change(BaseModel):
    model_config = ConfigDict(extra="forbid")

    path: str


class Add(_Change):
    """A new file of ``lines``."""

    kind: Literal["add"] = "add"
    lines: list[str] = Field(default_factory=list)

    def after(self, before: str | None) -> str:
        if before is not None:
            raise Refused(f"{self.path}: already exists")
        return _joined(self.lines)


class Delete(_Change):
    kind: Literal["delete"] = "delete"

    def after(self, before: str | None) -> None:
        _there(self.path, before)


class Hunk(BaseModel):
    """``old`` lines become ``new``, after the line ``context``; ``eof`` looks from the end."""

    context: str = ""
    old: list[str] = Field(default_factory=list)
    new: list[str] = Field(default_factory=list)
    eof: bool = False


class Update(_Change):
    """``hunks``, in the order they come in the file."""

    kind: Literal["update"] = "update"
    hunks: list[Hunk] = Field(default_factory=list)

    def after(self, before: str | None) -> str:
        lines = _there(self.path, before).split("\n")
        if lines[-1] == "":
            lines.pop()
        cursor = 0
        edits: list[tuple[int, int, list[str]]] = []
        for number, hunk in enumerate(self.hunks, 1):
            if hunk.context:
                cursor = self._find([hunk.context], lines, cursor, number) + 1
            old, new = hunk.old, hunk.new
            if not old:  # only additions: at the end
                edits.append((len(lines), 0, new))
                continue
            if old[-1] == "" and _seek(lines, old, cursor, hunk.eof) is None:
                # a trailing blank line the file does not have
                old, new = old[:-1], new[:-1] if new[-1:] == [""] else new
            at = self._find(old, lines, cursor, number, eof=hunk.eof)
            edits.append((at, len(old), new))
            cursor = at + len(old)
        for at, size, new in sorted(edits, key=lambda edit: edit[0], reverse=True):
            lines[at : at + size] = new
        return _joined(lines)

    def _find(
        self, want: list[str], lines: list[str], start: int, number: int, *, eof: bool = False
    ) -> int:
        at = _seek(lines, want, start, eof)
        if at is None:
            raise Refused(
                f"{self.path}: hunk {number} not found; the file is unchanged. Looked for:\n"
                + "\n".join(want)
                + _closest(want, lines)
            )
        return at


class Replace(_Change):
    """In the file at `path`, `old_str` becomes `new_str`. `old_str` is matched exactly,
    whitespace included, and must be there once, unless `replace_all` changes every one."""

    kind: Literal["replace"]
    old_str: str = Field(min_length=1)
    new_str: str
    replace_all: bool = False

    def after(self, before: str | None) -> str:
        text = _there(self.path, before)
        pieces = text.split(self.old_str)
        count = len(pieces) - 1
        if count == 0:
            raise Refused(
                f"{self.path}: old_str not found; the file is unchanged. Looked for:\n"
                + self.old_str
                + _closest(self.old_str.split("\n"), text.split("\n"))
            )
        if count > 1 and not self.replace_all:
            raise Refused(
                f"{self.path}: old_str is there {count} times (lines {self._lines(pieces)}); the"
                " file is unchanged. Add the lines around the one you mean, or set replace_all"
            )
        return self.new_str.join(pieces)

    def _lines(self, pieces: list[str]) -> str:
        """The line each match starts on: a match follows each of ``pieces`` but the last."""
        before = (self.old_str.join(pieces[:n]) for n in range(1, len(pieces)))
        return ", ".join(str(text.count("\n") + 1) for text in before)


class Write(_Change):
    """The file at `path` becomes `file_text`, all of it, whether or not it was there."""

    kind: Literal["write"]
    file_text: str

    def after(self, before: str | None) -> str:
        del before
        return self.file_text


#: One file's change: ``after`` gives its text from its text before; ``None`` is no file.
Change: TypeAlias = Annotated[Add | Update | Delete | Replace | Write, Field(discriminator="kind")]
#: A list of them as JSON.
CHANGES: TypeAdapter[list[Change]] = TypeAdapter(list[Change])


@dataclass(frozen=True)
class Edited:
    """What :func:`apply` did: each file's text before and after, ``None`` for no file."""

    before: Mapping[Path, str | None]
    after: Mapping[Path, str | None]
    #: ``M path`` or ``D path`` for each file, by the path the change gave.
    changed: Sequence[str]

    def text(self) -> str:
        return "\n".join(self.changed)

    def undo(self) -> None:
        """Every file as it was before."""
        _put(self.before, self.after)


def within(folder: Path) -> Callable[[str], Path]:
    """Where a path relative to ``folder`` is; one that leaves it, by a link too, is refused."""
    root = folder.resolve()

    def at(path: str) -> Path:
        found = (root / path).resolve()
        if not found.is_relative_to(root):
            raise Refused(f"{path}: outside the folder you may write")
        return found

    return at


def apply(changes: Sequence[Change], at: Callable[[str], Path]) -> Edited:
    """Make ``changes`` in order: all of them, or none and :class:`Refused`. ``at`` says where a
    path is, and raises for one the caller may not write (:func:`within`)."""
    before: dict[Path, str | None] = {}
    after: dict[Path, str | None] = {}
    named: dict[Path, str] = {}
    for change in changes:
        path = at(change.path)
        if path not in after:
            before[path] = after[path] = _read(path, change.path)
        after[path] = change.after(after[path])
        named[path] = change.path
    _put(after, before)
    changed = [f"{'D' if after[path] is None else 'M'} {name}" for path, name in named.items()]
    return Edited(before, after, changed)


def _read(path: Path, name: str) -> str | None:
    if not path.exists():
        return None
    if not path.is_file():
        raise Refused(f"{name}: not a file")
    if (size := path.stat().st_size) > MAX_EDIT_BYTES:
        raise Refused(f"{name}: {size} bytes, too large to edit: change it with a command")
    try:
        return path.read_bytes().decode()
    except UnicodeDecodeError as error:
        raise Refused(f"{name}: not a text file") from error


def _put(texts: Mapping[Path, str | None], old: Mapping[Path, str | None]) -> None:
    """Each file as its text, or, when one cannot be written, every file as ``old`` has it."""
    contents, kept = _encoded(texts), _encoded(old)
    begun: list[Path] = []
    try:
        for path, content in contents.items():
            begun.append(path)
            _put_one(path, content)
    except OSError:
        for path in begun:
            # the last may be cut short, or never opened: then writing it would fail again
            if _held(path) != kept[path]:
                _put_one(path, kept[path])
        raise


def _encoded(texts: Mapping[Path, str | None]) -> dict[Path, bytes | None]:
    return {path: None if text is None else text.encode() for path, text in texts.items()}


def _held(path: Path) -> bytes | None:
    return path.read_bytes() if path.is_file() else None


def _put_one(path: Path, content: bytes | None) -> None:
    if content is None:
        path.unlink(missing_ok=True)
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)


def _joined(lines: Sequence[str]) -> str:
    return "".join(f"{line}\n" for line in lines)


def _there(path: str, text: str | None) -> str:
    if text is None:
        raise Refused(f"{path}: no such file")
    return text


_NORMS: tuple[Callable[[str], str], ...] = (str, str.rstrip, str.strip)


def _seek(lines: list[str], want: list[str], start: int, eof: bool) -> int | None:
    """Where ``want`` is: exactly, then without trailing, then without surrounding whitespace
    (Codex's order); from the end when ``eof``."""
    last = len(lines) - len(want)
    for norm in _NORMS:
        target = [norm(line) for line in want]
        given = [norm(line) for line in lines]
        for at in range(last, start - 1, -1) if eof else range(start, last + 1):
            if given[at : at + len(want)] == target:
                return at
    return None


def _closest(want: list[str], lines: list[str]) -> str:
    """The lines most like the first of ``want`` with text, numbered; empty when none is."""
    first = next((line for line in want if line.strip()), "")
    near = difflib.get_close_matches(first, lines, n=3, cutoff=0.5)
    found = "".join(f"\n  line {lines.index(line) + 1}: {line}" for line in near)
    return f"\nClosest lines:{found}" if found else ""
