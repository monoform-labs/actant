"""The file tools, over a sandbox."""

from __future__ import annotations

import base64
import io
import re
from pathlib import Path

import pytest
from PIL import Image

from actant.core import JSONObject
from actant.infra.blocks import InlineImageBlock
from actant.infra.sandbox import (
    LocalSandbox,
    LocalSandboxProvider,
    SandboxAccess,
    SandboxRunner,
    SandboxSpec,
)
from actant.llm.providers.anthropic import AnthropicProvider
from actant.llm.providers.gemini import GeminiProvider
from actant.llm.providers.openai import OpenAIProvider
from actant.tools import FunctionTool, ToolResult
from actant.tools.base import CallContext
from actant.tools.files import (
    Refused,
    apply_patch,
    edit_files,
    file_tools,
    read_file,
    write,
)
from actant.tools.files.inside import MAX_BYTES

pytestmark = pytest.mark.asyncio


@pytest.fixture
def box(tmp_path: Path) -> LocalSandbox:
    (tmp_path / "agents/kid").mkdir(parents=True)
    return LocalSandbox(tmp_path)


def _ctx(box: LocalSandbox, access: SandboxAccess | None = None) -> CallContext:
    return CallContext("a", "t", "r", "tc", "turn", sandbox=box, sandbox_access=access)


async def call(
    tool: FunctionTool, box: LocalSandbox, access: SandboxAccess | None = None, **args: object
) -> ToolResult:
    params: JSONObject = args  # pyright: ignore[reportAssignmentType]
    return await (await tool.build(params, _ctx(box, access))).execute()


WRITE = {"kind": "write", "path": "a/b.txt", "file_text": "one\ntwo\nthree\n"}
REPLACE = {"kind": "replace", "path": "a/b.txt", "old_str": "two", "new_str": "2"}


async def test_each_models_edit_tool_is_the_one_its_client_names() -> None:
    clients = [
        OpenAIProvider("gpt-6", api_key="k"),
        AnthropicProvider("claude-opus-5-6", api_key="k"),
        GeminiProvider("gemini-3.8-flash", api_key="k"),
    ]
    named = [[tool.name for tool in file_tools(client)] for client in clients]
    assert named == [["read_file", client.edit_format] for client in clients]
    assert [client.edit_format for client in clients] == [
        "apply_patch",
        "edit_files",
        "edit_files",
    ]


async def test_files_are_written_read_and_edited_in_both_formats(box: LocalSandbox) -> None:
    done = await call(edit_files, box, changes=[WRITE, REPLACE])
    assert done.output == "M a/b.txt"
    read = await call(read_file, box, path="a/b.txt", first_line=2, lines=1)
    assert read.output == "2\n[more follows, from line 3]"
    body = "*** Update File: a/b.txt\n-2\n+two\n*** Delete File: gone\n"
    refused = await call(apply_patch, box, patch=body)
    assert refused.error == "gone: no such file"
    (box.root / "gone").touch()
    assert (await call(apply_patch, box, patch=body)).output == "M a/b.txt\nD gone"
    assert (await call(read_file, box, path="a/b.txt")).output == "one\ntwo\nthree\n"
    assert "must start with" in ((await call(apply_patch, box, patch="two")).error or "")
    assert sorted(path.name for path in box.root.iterdir()) == ["a", "agents"]  # nothing staged


async def test_an_edit_longer_than_a_command_line_is_made(box: LocalSandbox) -> None:
    text = "0123456789\n" * 50_000
    assert (await call(edit_files, box, changes=[{**WRITE, "file_text": text}])).is_success()
    assert (box.root / "a/b.txt").read_text() == text


async def test_an_agent_with_its_own_user_works_in_its_own_folder(
    box: LocalSandbox, monkeypatch: pytest.MonkeyPatch
) -> None:
    (box.root / "shared").write_text("for all")
    access = SandboxAccess("agent-kid", ("agents/kid",))
    run, seen = box.exec, []

    async def watched(argv, *, access=None, **options):
        seen.append(access)
        return await run(argv, **options)

    monkeypatch.setattr(box, "exec", watched)
    assert (await call(edit_files, box, access, changes=[WRITE])).is_success()
    await write(box, _ctx(box, access), "c.bin", b"\0")
    shared = await call(read_file, box, access, path=str(box.root / "shared"))
    assert shared.output == "for all"
    escape = {**WRITE, "path": "../other.txt"}
    assert "outside" in ((await call(edit_files, box, access, changes=[escape])).error or "")
    with pytest.raises(Refused, match="outside"):
        await write(box, _ctx(box, access), "../c.bin", b"\0")
    assert seen == [access] * 5
    assert sorted(path.name for path in (box.root / "agents/kid").iterdir()) == ["a", "c.bin"]


async def test_an_agents_file_named_as_a_module_is_not_run(box: LocalSandbox) -> None:
    for name in ("base64", "json", "types"):
        (box.root / f"{name}.py").write_text("raise SystemExit('shadowed')")
    assert (await call(edit_files, box, changes=[WRITE])).output == "M a/b.txt"
    assert (await call(read_file, box, path="a/b.txt")).output == WRITE["file_text"]


async def test_the_guides_service_keeps_takes_back_and_refuses_an_edit(tmp_path: Path) -> None:
    guide = (Path(__file__).parents[1] / "docs/tools-guide.md").read_text()
    [example] = [b for b in re.findall(r"```python\n(.*?)```", guide, re.S) if "class Script" in b]
    (tmp_path / "guide_script.py").write_text(example)
    spec = SandboxSpec(
        services={"script": "guide_script:Script"}, env={"PYTHONPATH": str(tmp_path)}
    )
    box = await LocalSandboxProvider(tmp_path / "boxes").open(spec, sandbox_id="t")
    main = {"path": "main.py"}
    edits = [
        {**main, "kind": "write", "file_text": "x = 1\n"},
        {**main, "kind": "replace", "old_str": "1", "new_str": "1 / 0"},
        {**main, "kind": "replace", "old_str": "2", "new_str": "3"},
    ]
    try:
        async with SandboxRunner("script") as runner:
            kept, undone, refused = [
                await runner.call("edit_files", {"changes": [edit]}, key="t", sandbox=box)
                for edit in edits
            ]
        assert (kept.text, kept.error) == ("M main.py", None)
        assert "not applied: " in (undone.error or "") and "ZeroDivisionError" in str(undone.error)
        assert await box.read("main.py") == b"x = 1\n"
        said = "main.py: old_str not found; the file is unchanged. Looked for:\n2"
        assert refused.error == said  # and no traceback
    finally:
        await box.close()


async def test_a_large_file_is_read_in_bounded_parts(box: LocalSandbox) -> None:
    (box.root / "log").write_text("0123456789\n" * 100_000)
    (box.root / "one-line").write_text("x" * 1_000_000)
    for path, line in (("log", 3637), ("one-line", 1)):
        read = await call(read_file, box, path=path, lines=100_000)
        said = f"\n[cut within line {line}: a read returns {MAX_BYTES} bytes at most]"
        assert str(read.output).endswith(said)
        assert len(str(read.output)) == MAX_BYTES + len(said)


async def test_a_picture_is_shown_upright_and_no_larger_than_a_model_sees(
    box: LocalSandbox,
) -> None:
    turned = Image.Exif()
    turned[0x0112] = 6  # a camera held on its side
    Image.new("RGB", (5000, 100), "red").save(box.root / "p.jpg", exif=turned)
    seen = await call(read_file, box, path="p.jpg")
    [image] = [b for b in seen.content_blocks or [] if isinstance(b, InlineImageBlock)]
    assert Image.open(io.BytesIO(base64.b64decode(image.source.data))).size == (41, 2048)


async def test_a_binary_or_missing_file_says_what_it_is(box: LocalSandbox) -> None:
    (box.root / "b").write_bytes(b"\0\1")
    assert "b is a binary file" in ((await call(read_file, box, path="b")).error or "")
    assert "No such file" in ((await call(read_file, box, path="none")).error or "")
