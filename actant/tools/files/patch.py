"""The ``apply_patch`` format, read into changes.

::

    *** Begin Patch
    *** Add File: path          then `+` lines
    *** Update File: path       then hunks:
    @@ optional context line    ` ` context, `-` old, `+` new; `*** End of File` pins the end
    *** Delete File: path
    *** End Patch
"""

from __future__ import annotations

from actant.tools.files.changes import Add, Change, Delete, Hunk, Refused, Update

BEGIN, END, EOF = "*** Begin Patch", "*** End Patch", "*** End of File"
MOVE = "*** Move to: "
_HEADERS: dict[str, type[Add | Update | Delete]] = {
    "*** Add File: ": Add,
    "*** Update File: ": Update,
    "*** Delete File: ": Delete,
}


def parse(patch: str) -> list[Change]:
    """The changes ``patch`` makes, or :class:`Refused`. A wrapper left out around whole file
    sections is allowed."""
    lines = patch.strip().splitlines()
    if lines and lines[0].startswith(tuple(_HEADERS)):
        lines.insert(0, BEGIN)
    if lines and lines[0].strip() == BEGIN and lines[-1].strip() != END:
        lines.append(END)
    if not lines or lines[0].strip() != BEGIN:
        raise _bad(f"it must start with {BEGIN!r} and end with {END!r}")
    changes: list[Change] = []
    for number, line in enumerate(lines[1:-1], 2):
        header = next((prefix for prefix in _HEADERS if line.startswith(prefix)), None)
        if header is not None:
            changes.append(_HEADERS[header](path=line.removeprefix(header).strip()))
            continue
        change = changes[-1] if changes else None
        if isinstance(change, Add):
            if not line.startswith("+"):
                raise _bad(f"line {number}: an added file's lines start with +")
            change.lines.append(line[1:])
        elif isinstance(change, Update):
            _read_hunk_line(change, line, number)
        else:
            raise _bad(f"line {number} is outside a file: {line!r}")
    if not changes:
        raise _bad("no file in it")
    return changes


def _read_hunk_line(change: Update, line: str, number: int) -> None:
    hunks = change.hunks
    if line.startswith(MOVE):
        raise _bad(
            f"line {number}: moving {change.path} is not supported; add the new file and delete"
            " the old"
        )
    if line.startswith("@@"):
        hunks.append(Hunk(context=line[2:].strip()))
    elif line.strip() == EOF and hunks:
        hunks[-1].eof = True
    elif line[:1] in ("", " ", "-", "+"):
        if not hunks:  # the first hunk may leave out its @@
            hunks.append(Hunk())
        if line[:1] != "+":
            hunks[-1].old.append(line[1:])
        if line[:1] != "-":
            hunks[-1].new.append(line[1:])
    else:
        raise _bad(
            f"line {number} of {change.path} starts with none of ' ', '-', '+', '@@': {line!r}"
        )


def _bad(why: str) -> Refused:
    return Refused(f"patch not applied: {why}")
