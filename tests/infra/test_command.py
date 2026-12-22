"""A command is over when it says, whatever it leaves running."""

from __future__ import annotations

import asyncio
import sys
import time

import pytest

from actant.infra.sandbox.command import run_command

#: Leaves its process group, and holds the pipes it was given.
_ESCAPES = (
    "import os,time\nif os.fork()==0:\n os.setsid(); time.sleep(8); os._exit(0)\ntime.sleep(60)"
)


async def test_a_command_reads_its_input_and_returns_both_outputs() -> None:
    script = "cat; echo problem >&2; exit 3"
    data = b"x" * 300_000
    assert await run_command(["sh", "-c", script], timeout=10, stdin=data) == (
        3,
        data,
        b"problem\n",
    )
    assert (await run_command(["true"], timeout=10, stdin=data)).returncode == 0  # unread
    assert (await run_command(["echo", "x"], timeout=10, capture=False)).stdout == b""


async def test_a_timeout_returns_what_was_written() -> None:
    done = await run_command(["sh", "-c", "echo hello; sleep 30"], timeout=0.5)
    assert done == (None, b"hello\n", b"")


@pytest.mark.parametrize("how", ["timeout", "cancel"])
async def test_a_child_that_left_the_group_does_not_outlast_the_command(how: str) -> None:
    started = time.monotonic()
    command = [sys.executable, "-c", _ESCAPES]
    task = asyncio.create_task(run_command(command, timeout=0.5 if how == "timeout" else 60))
    await asyncio.sleep(0.5)
    if how == "cancel":
        task.cancel()
    await asyncio.wait([task])
    assert task.cancelled() == (how == "cancel")
    assert time.monotonic() - started < 6
