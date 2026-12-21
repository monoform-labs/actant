"""The SDK can exit during validation before it installs the shutdown handler."""

import asyncio
from unittest.mock import AsyncMock, Mock

import pytest
import temporalio.worker

from actant.runtime import AgentRuntime
from actant.runtime.stores import InMemoryRuntimeStores


@pytest.mark.parametrize("exit_kind", ["cancel", "reject", "normal"])
async def test_early_worker_exit_releases_its_shutdown_waiters(monkeypatch, exit_kind):
    validating, leave, finished = (asyncio.Event() for _ in range(3))
    waiting, closed = asyncio.Queue(), asyncio.Queue()

    class Worker:
        async def run(self):
            validating.set()
            await leave.wait()
            if exit_kind == "reject":
                raise ValueError("namespace rejected")
            finished.set()

        async def shutdown(self):
            waiting.put_nowait(True)
            try:
                await finished.wait()
            finally:
                closed.put_nowait(True)

    worker = Worker()
    monkeypatch.setattr(temporalio.worker, "Worker", Mock(return_value=worker))
    runtime = AgentRuntime(
        client=Mock(), stores=InMemoryRuntimeStores(), resolve_agent=AsyncMock()
    )
    monkeypatch.setattr(runtime, "_recover_pending", AsyncMock())
    polling = asyncio.create_task(runtime.run_worker())
    await asyncio.wait_for(validating.wait(), 2)
    callers = [asyncio.create_task(runtime.shutdown()) for _ in range(3)]
    try:
        for _ in callers:
            await asyncio.wait_for(waiting.get(), 2)
        callers[0].cancel()
        with pytest.raises(asyncio.CancelledError):
            await callers[0]
        assert not polling.done() and not any(t.done() for t in callers[1:])
        if exit_kind == "cancel":
            polling.cancel()
            with pytest.raises(asyncio.CancelledError):
                await polling
        else:
            leave.set()
            if exit_kind == "reject":
                with pytest.raises(ValueError, match="namespace rejected"):
                    await polling
            else:
                await polling
        await asyncio.wait_for(asyncio.gather(*callers[1:]), 1)
        assert closed.qsize() == len(callers)
        await runtime.shutdown()
    finally:
        leave.set()
        finished.set()
        await asyncio.gather(polling, *callers, return_exceptions=True)
