"""A scan owns its children. A slow channel cannot suspend other channels."""

import asyncio
from unittest.mock import AsyncMock

import pytest

from actant.runtime import AgentRuntime, recovery


async def test_failed_one_shot_scan_joins_siblings_before_returning(stores, monkeypatch):
    runtime = AgentRuntime(client=AsyncMock(), stores=stores)
    started, failed, release, finished = (asyncio.Event() for _ in range(4))

    async def slow(limit):
        assert limit == 4
        started.set()
        try:
            await release.wait()
        finally:
            finished.set()
        return 0

    async def fail(limit):
        await started.wait()
        failed.set()
        raise RuntimeError("scan failed")

    monkeypatch.setattr(runtime, "_wake_pending", slow)
    monkeypatch.setattr(runtime, "_notify_pending", fail)
    sweep = asyncio.create_task(runtime.reconcile_pending(limit=4))
    try:
        await asyncio.wait_for(failed.wait(), 2)
        early, _ = await asyncio.wait({sweep}, timeout=0.1)
    finally:
        release.set()
        with pytest.raises(RuntimeError, match="scan failed"):
            await asyncio.wait_for(sweep, 3)
        await asyncio.wait_for(finished.wait(), 2)
    assert not early


@pytest.mark.parametrize("issue", ["blocked", "failure", "cancelled"])
async def test_worker_channels_advance_independently_and_join_at_shutdown(
    stores, monkeypatch, caplog, issue
):
    monkeypatch.setattr(recovery, "POLL_INTERVAL", 0.01, raising=False)
    runtime = AgentRuntime(client=AsyncMock(), stores=stores)
    started, retried, progress, finished, release = (asyncio.Event() for _ in range(5))
    calls = 0
    scans = 0

    async def notice(limit):
        nonlocal calls
        calls += 1
        started.set()
        if calls == 1:
            if issue == "failure":
                raise RuntimeError("private event body")
            if issue == "cancelled":
                raise asyncio.CancelledError()
        else:
            retried.set()
        try:
            await release.wait()
        finally:
            finished.set()
        return 0

    async def wake(limit):
        nonlocal scans
        await started.wait()
        scans += 1
        if scans >= 2:
            progress.set()
        return 0

    monkeypatch.setattr(runtime, "_wake_pending", wake)
    monkeypatch.setattr(runtime, "_notify_pending", notice)
    worker = asyncio.create_task(runtime._recover_pending())
    try:
        await asyncio.wait_for(progress.wait(), 1.5)
        if issue != "blocked":
            await asyncio.wait_for(retried.wait(), 1.5)
    finally:
        worker.cancel()
        try:
            await asyncio.wait_for(asyncio.gather(worker, return_exceptions=True), 2)
        finally:
            release.set()
    assert finished.is_set() and calls == (1 if issue == "blocked" else 2)
    assert "private event body" not in caplog.text
