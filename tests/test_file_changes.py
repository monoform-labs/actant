"""Changes to files: what each format makes of a text, and the one function that makes them."""

from __future__ import annotations

import resource
from pathlib import Path

import pytest

from actant.tools.files import Edited, Refused, Replace, Write, apply, parse, within


def _patch(body: str) -> str:
    return f"*** Begin Patch\n{body}*** End Patch"


def _edit(folder: Path, body: str) -> Edited:
    return apply(parse(_patch(body)), within(folder))


def _replace(old: str, new: str, every: bool = False) -> Replace:
    return Replace(kind="replace", path="main.py", old_str=old, new_str=new, replace_all=every)


@pytest.fixture
def main(tmp_path: Path) -> Path:
    path = tmp_path / "main.py"
    path.write_text("a = 1\nb = 2\na = 1\n")
    return path


# --- each format, on a text ----------------------------------------------------------


@pytest.mark.parametrize(
    "hunks,after",
    [
        ("-a = 1\n+a = 9\n", "a = 9\nb = 2\na = 1\n"),  # its @@ left out
        ("@@ b = 2\n-a = 1\n+a = 9\n", "a = 1\nb = 2\na = 9\n"),
        ("@@\n-a = 1\n+a = 9\n*** End of File\n", "a = 1\nb = 2\na = 9\n"),
        ("@@\n-  b = 2  \n+b = 3\n", "a = 1\nb = 3\na = 1\n"),
        ("@@\n+c = 3\n", "a = 1\nb = 2\na = 1\nc = 3\n"),
        ("@@\n-a = 1\n-b = 2\n@@\n-a = 1\n", ""),
    ],
)
def test_an_update_applies_its_hunks(main: Path, hunks: str, after: str) -> None:
    assert _edit(main.parent, f"*** Update File: main.py\n{hunks}").text() == "M main.py"
    assert main.read_text() == after


@pytest.mark.parametrize(
    "patch,why",
    [
        ("a = 1", "must start with"),
        (_patch(""), "no file in it"),
        (_patch("-a\n"), "outside a file"),
        (_patch("*** Add File: n\nno plus\n"), "start with \\+"),
        (_patch("*** Update File: n\n*** Move to: m\n"), "moving n is not supported"),
        (_patch("*** Update File: n\nno sign\n"), "line 3 of n starts with none of"),
    ],
)
def test_a_patch_that_cannot_be_read_says_why(patch: str, why: str) -> None:
    with pytest.raises(Refused, match=why):
        parse(patch)


def test_a_patch_without_its_wrapper_is_read() -> None:
    assert parse("*** Delete File: n") == parse(_patch("*** Delete File: n\n"))


def test_text_there_twice_is_refused_with_its_lines_unless_all_are_asked_for() -> None:
    before = "a = 1\nb = 2\na = 1\n"
    with pytest.raises(Refused, match=r"2 times \(lines 1, 3\)"):
        _replace("a = 1", "a = 9").after(before)
    assert _replace("a = 1", "a = 9", every=True).after(before) == "a = 9\nb = 2\na = 9\n"


def test_text_that_differs_in_whitespace_is_refused_and_the_closest_line_is_named() -> None:
    with pytest.raises(Refused, match="line 2:     width = 0.60"):
        _replace("\twidth = 0.60", "\twidth = 0.7").after("def build():\n    width = 0.60\n")


# --- making them ---------------------------------------------------------------------


def test_changes_read_what_those_before_them_left(main: Path) -> None:
    done = _edit(
        main.parent,
        "*** Add File: sub/new.py\n+one\n*** Delete File: main.py\n"
        "*** Add File: ./main.py\n+two\n*** Update File: main.py\n@@\n-two\n+three\n",
    )
    assert done.text() == "M sub/new.py\nM main.py"
    assert main.read_text() == "three\n"
    done.undo()
    assert main.read_text() == "a = 1\nb = 2\na = 1\n"
    assert not (main.parent / "sub/new.py").exists()


@pytest.mark.parametrize(
    "last,why",
    [
        ("*** Update File: missing.py\n@@\n-no\n+yes\n", "no such file"),
        ("*** Add File: n\n+twice\n", "already exists"),
        ("*** Add File: ../out.py\n+escape\n", "outside the folder"),
        ("*** Add File: link/out.py\n+escape\n", "outside the folder"),
        ("*** Delete File: sub\n", "not a file"),
        ("*** Delete File: big\n", "too large"),
        ("*** Update File: binary\n", "not a text file"),
    ],
)
def test_one_change_refused_leaves_every_file(main: Path, last: str, why: str) -> None:
    (main.parent / "sub").mkdir()
    (main.parent / "link").symlink_to("/")
    (main.parent / "big").write_bytes(b"x" * 1_000_001)
    (main.parent / "binary").write_bytes(b"\xff\xfe")
    with pytest.raises(Refused, match=why):
        _edit(main.parent, "*** Delete File: main.py\n*** Add File: n\n+n\n" + last)
    assert main.read_text() == "a = 1\nb = 2\na = 1\n"
    assert not (main.parent / "n").exists()


def test_a_file_that_cannot_be_written_puts_back_those_before_it(main: Path) -> None:
    changes = [
        Write(kind="write", path="main.py", file_text="new\n"),
        Write(kind="write", path="main.py/inside", file_text=""),
    ]
    with pytest.raises(OSError):
        apply(changes, within(main.parent))
    assert main.read_text() == "a = 1\nb = 2\na = 1\n"


def test_a_write_that_fails_halfway_leaves_no_file_cut_short(main: Path) -> None:
    notes = main.parent / "notes"
    notes.write_text("old\n")
    files, hard = resource.getrlimit(resource.RLIMIT_FSIZE)
    long = Write(kind="write", path="notes", file_text="x" * 5000)
    resource.setrlimit(resource.RLIMIT_FSIZE, (1000, hard))  # as a full disk: part is written
    try:
        with pytest.raises(OSError):
            apply([_replace("b = 2", "b = 3"), long], within(main.parent))
    finally:
        resource.setrlimit(resource.RLIMIT_FSIZE, (files, hard))
    assert main.read_text() == "a = 1\nb = 2\na = 1\n" and notes.read_text() == "old\n"


def test_an_app_says_who_may_write_a_path_and_what_follows_an_edit(main: Path) -> None:
    """A build after an edit, and an edit taken back when its script fails."""

    def own(path: str) -> Path:
        if path != "main.py":
            raise PermissionError(f"{path}: you may write only main.py")
        return main

    with pytest.raises(PermissionError, match="only main.py"):
        apply([Write(kind="write", path="other.py", file_text="")], own)
    done = apply([_replace("b = 2", "b = (")], own)
    with pytest.raises(SyntaxError):
        compile(main.read_text(), "main.py", "exec")
    done.undo()
    assert main.read_text() == "a = 1\nb = 2\na = 1\n" and list(done.after) == [main]
