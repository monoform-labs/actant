"""One command as a subprocess, bounded in time."""

from __future__ import annotations

import asyncio
import contextlib
import os
import signal
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import NamedTuple


#: How long a killed command's last output is waited for.
KILLED_WAIT_S = 2.0


class Finished(NamedTuple):
    #: ``None``: killed at the timeout.
    returncode: int | None
    stdout: bytes
    stderr: bytes


async def run_command(
    argv: Sequence[str],
    *,
    timeout: float,
    cwd: Path | None = None,
    env: Mapping[str, str] | None = None,
) -> Finished:
    """Run ``argv`` to its end. A timeout or a cancel kills it and all it started."""
    process = await asyncio.create_subprocess_exec(
        *argv,
        cwd=cwd,
        env=env,
        stdin=asyncio.subprocess.DEVNULL,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
        start_new_session=True,
    )
    stdout, stderr = bytearray(), bytearray()
    ending = asyncio.ensure_future(_to_its_end(process, stdout, stderr))
    try:
        ended, _ = await asyncio.wait([ending], timeout=timeout)
    finally:
        if not ending.done():
            signal_group(process, signal.SIGKILL)
            # Something it started may have left the group and still hold its pipes.
            await asyncio.wait([ending], timeout=KILLED_WAIT_S)
            ending.cancel()
    if ended:
        ending.result()
    return Finished(process.returncode if ended else None, bytes(stdout), bytes(stderr))


async def _to_its_end(
    process: asyncio.subprocess.Process, stdout: bytearray, stderr: bytearray
) -> None:
    async def read(pipe: asyncio.StreamReader | None, into: bytearray) -> None:
        while pipe is not None and (data := await pipe.read(65536)):
            into += data

    await asyncio.gather(read(process.stdout, stdout), read(process.stderr, stderr))
    await process.wait()


def signal_group(process: asyncio.subprocess.Process, signum: int) -> None:
    """Signal a process started in a session of its own, and every process it started."""
    with contextlib.suppress(ProcessLookupError):
        os.killpg(process.pid, signum)
