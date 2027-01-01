"""The tools an agent reads and edits its sandbox's files with.

They work from the sandbox's root, or, for an agent with a ``sandbox_access``, from the first
folder it owns and as its own user. Changes stay inside that folder. The sandbox's ``python``
needs actant, as its services do, and Pillow to show a picture.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Annotated
from uuid import uuid4

from pydantic import Field

from actant.infra.sandbox import Sandbox
from actant.infra.sandbox.protocol import CallResponse
from actant.llm.base import EditFormat, LLMClient
from actant.tools.base import CallContext, Tool, ToolResult
from actant.tools.files.changes import (
    CHANGES,
    Change,
    Edited,
    Refused,
    Replace,
    Write,
    apply,
    within,
)
from actant.tools.files.patch import parse
from actant.tools.function import FunctionTool, tool
from actant.tools.service import to_tool_result

__all__ = [
    "Change",
    "Edited",
    "Refused",
    "Replace",
    "Write",
    "apply",
    "apply_patch",
    "edit_files",
    "file_tools",
    "parse",
    "read_file",
    "within",
    "write",
]

#: Named, not imported: ``-m`` on a module its own package imports would load it twice.
_INSIDE = "actant.tools.files.inside"
_TIMEOUT_S = 60


@tool(retry_safe=True)
async def read_file(
    path: Annotated[str, Field(description="Relative to the working folder, or absolute.")],
    sandbox: Sandbox,
    ctx: CallContext,
    first_line: Annotated[int, Field(ge=1)] = 1,
    lines: Annotated[int, Field(ge=1)] = 1000,
) -> ToolResult:
    """Read a text file, or look at a picture, in your sandbox."""
    found = await _inside(sandbox, ctx, ["read", path, str(first_line), str(lines)])
    return await to_tool_result(found, thread_id=ctx.thread_id, store=ctx.asset_store)


@tool
async def apply_patch(patch: str, sandbox: Sandbox, ctx: CallContext) -> ToolResult:
    """Apply a patch to files in your sandbox (*** Begin Patch / *** Add File: / *** Update File:
    / *** Delete File: / *** End Patch), paths relative to the working folder: all of it or none."""
    try:
        changes = parse(patch)
    except Refused as error:
        return ToolResult.fail(str(error))
    return await _edit(sandbox, ctx, changes)


@tool
async def edit_files(
    changes: list[Replace | Write], sandbox: Sandbox, ctx: CallContext
) -> ToolResult:
    """Edit files in your sandbox, paths relative to the working folder. The changes are made in
    order, all or none: put those that belong together in one call."""
    return await _edit(sandbox, ctx, changes)


_EDITORS: dict[EditFormat, FunctionTool] = {"apply_patch": apply_patch, "edit_files": edit_files}


def file_tools(llm: LLMClient) -> tuple[Tool, ...]:
    """``read_file``, and the edit tool of ``llm``'s format: ``llm.edit_format`` is its name."""
    return read_file, _EDITORS[llm.edit_format]


async def write(sandbox: Sandbox, ctx: CallContext, path: str, data: bytes) -> None:
    """Write a file as the caller, for an app's own tool. A sandbox writes as root, so a caller
    with its own user copies it into place."""
    if ctx.sandbox_access is None:
        return await sandbox.write(path, data)
    placed = await _inside(sandbox, ctx, ["place", await _staged(sandbox, ctx, data), path])
    if placed.error is not None:
        raise Refused(placed.error)


async def _edit(sandbox: Sandbox, ctx: CallContext, changes: Sequence[Change]) -> ToolResult:
    # in a file: a command line holds at most 128 KB in one argument
    staged = await _staged(sandbox, ctx, CHANGES.dump_json(list(changes)))
    done = await _inside(sandbox, ctx, ["edit", staged])
    return await to_tool_result(done, thread_id=ctx.thread_id, store=ctx.asset_store)


def _folder(ctx: CallContext) -> str | None:
    """Where the caller works; ``None`` is the root."""
    return ctx.sandbox_access.writable[0] if ctx.sandbox_access else None


async def _staged(sandbox: Sandbox, ctx: CallContext, data: bytes) -> str:
    """``data`` in a file of the caller's folder, for the command that takes it: its name."""
    name = f".staged-{uuid4().hex}"
    folder = _folder(ctx)
    await sandbox.write(f"{folder}/{name}" if folder else name, data)
    return name


async def _inside(sandbox: Sandbox, ctx: CallContext, args: Sequence[str]) -> CallResponse:
    done = await sandbox.exec(
        # -P: a file of the agent's named as a module must not be imported in that one's place
        ["python", "-P", "-m", _INSIDE, *args],
        cwd=_folder(ctx),
        timeout=_TIMEOUT_S,
        access=ctx.sandbox_access,
    )
    if not done.stdout:
        raise RuntimeError(done.stderr.strip()[-2000:] or f"exit {done.returncode}")
    return CallResponse.model_validate_json(done.stdout)
