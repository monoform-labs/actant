"""One command as a subprocess, bounded in time."""

from __future__ import annotations

import asyncio
import contextlib
import os
import signal
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import NamedTuple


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
    stdin: bytes | None = None,
    capture: bool = True,
) -> Finished:
    """Run ``argv`` to its end. A timeout or a cancel kills it and all it started. Without
    ``capture`` its stdout is dropped."""
    process = await asyncio.create_subprocess_exec(
        *argv,
        cwd=cwd,
        env=env,
        stdin=asyncio.subprocess.DEVNULL if stdin is None else asyncio.subprocess.PIPE,
        stdout=asyncio.subprocess.PIPE if capture else asyncio.subprocess.DEVNULL,
        stderr=asyncio.subprocess.PIPE,
        start_new_session=True,
    )
    try:
        stdout, stderr = await asyncio.wait_for(process.communicate(stdin), timeout)
    except TimeoutError:
        signal_group(process, signal.SIGKILL)
        stdout, stderr = await process.communicate()
        return Finished(None, stdout or b"", stderr)
    except asyncio.CancelledError:
        signal_group(process, signal.SIGKILL)
        await process.wait()
        raise
    return Finished(process.returncode, stdout or b"", stderr)


def signal_group(process: asyncio.subprocess.Process, signum: int) -> None:
    """Signal a process started in a session of its own, and every process it started."""
    with contextlib.suppress(ProcessLookupError):
        os.killpg(process.pid, signum)
