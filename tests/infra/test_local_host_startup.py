"""A host that cannot report readiness must be reaped without printing configuration."""

import asyncio
from pathlib import Path
from typing import Any
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock
import pytest

from actant.infra.sandbox import local, host
from actant.infra.sandbox.base import SandboxSpec
from actant.infra.sandbox.protocol import ServiceConfig


@pytest.mark.parametrize(
    "fault", ["cancel_before", "cancel_after", "timeout", "long", "bytes", "port", "wrong"]
)
async def test_host_startup_cleans_up_the_child_on_every_failed_handshake(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, fault: str
) -> None:
    entered, allow = asyncio.Event(), asyncio.Event()
    consumed = False

    async def read():
        nonlocal consumed
        if consumed:
            return b""
        consumed = True
        if fault == "cancel_after":
            entered.set()
            await allow.wait()
        if fault == "timeout":
            raise TimeoutError()
        if fault == "long":
            raise ValueError("oversized line")
        if fault == "bytes":
            return b"\xff"
        if fault == "port":
            return (host.READY_PREFIX + " 70000\n").encode()
        return b"unrecognized\n"

    child = SimpleNamespace(
        stdout=SimpleNamespace(readline=read),
        pid=0,
        wait=AsyncMock(),
        communicate=AsyncMock(),
        returncode=None,
    )

    async def spawn(*args: object, **kwargs: object):
        if fault == "cancel_before":
            entered.set()
            await allow.wait()
        return child

    stop = Mock()
    monkeypatch.setattr(local, "_signal_group", stop)
    monkeypatch.setattr(asyncio, "create_subprocess_exec", spawn)
    spec = SandboxSpec(
        services={"service": ServiceConfig(path="pkg:Service", env={"key": "private-detail"})}
    )
    launching = asyncio.create_task(local.start_host(spec, tmp_path))
    if fault.startswith("cancel"):
        await asyncio.wait_for(entered.wait(), 3)
        launching.cancel()
        allow.set()
        with pytest.raises(asyncio.CancelledError):
            await launching
    else:
        with pytest.raises(RuntimeError) as error:
            await launching
        assert "private-detail" not in str(error.value)

    assert stop.call_count == 1
    assert child.wait.await_count + child.communicate.await_count == 1


async def test_interrupted_start_reaps_a_real_local_process(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "delayed_ready.py").write_text(
        "from pathlib import Path\nimport time\nPath('waiting').touch()\ntime.sleep(30)\n"
    )
    monkeypatch.setattr(local, "ENTRY_MODULE", "delayed_ready")
    create = asyncio.create_subprocess_exec
    children: list[asyncio.subprocess.Process] = []

    async def capture(*args: Any, **kwargs: Any) -> asyncio.subprocess.Process:
        process = await create(*args, **kwargs)
        children.append(process)
        return process

    monkeypatch.setattr(asyncio, "create_subprocess_exec", capture)
    pending = asyncio.create_task(
        local.start_host(SandboxSpec(services={"s": "m:Service"}), tmp_path)
    )
    try:
        async with asyncio.timeout(5):
            while not (tmp_path / "waiting").is_file():
                if pending.done():
                    await pending
                await asyncio.sleep(0.01)
            pending.cancel()
            with pytest.raises(asyncio.CancelledError):
                await pending
        assert len(children) == 1 and children[0].returncode is not None
    finally:
        if not pending.done():
            pending.cancel()
            await asyncio.gather(pending, return_exceptions=True)
        for child in children:
            if child.returncode is None:
                child.kill()
                await child.wait()
