"""Opening and closing one shared instance is the host's responsibility."""

import asyncio

import pytest

from actant.infra.sandbox import host
from actant.infra.sandbox.protocol import CallRequest


def work(call_id: str) -> CallRequest:
    return CallRequest(service="s", key="k", method="use", call_id=call_id)


@pytest.mark.parametrize("fail", [False, True])
async def test_cancelling_the_first_waiter_does_not_abort_a_shared_open(fail: bool) -> None:
    started, release = asyncio.Event(), asyncio.Event()
    opened = []

    class Service:
        @classmethod
        async def open(cls):
            opened.append(True)
            started.set()
            await release.wait()
            if fail and len(opened) == 1:
                raise ValueError("failed to open")
            return cls()

        async def use(self) -> str:
            return "ready"

    serving = host.Host({"s": Service})
    first = asyncio.create_task(serving.call(work("a")))
    await asyncio.wait_for(started.wait(), 1)
    second = asyncio.create_task(serving.call(work("b")))
    await asyncio.sleep(0)
    await asyncio.sleep(0)
    try:
        await serving.cancel("a")
        assert (await first)[1].uncertain
    finally:
        release.set()
    _, other = await second
    if fail:
        assert other.error and "failed to open" in other.error
    else:
        assert other.text == "ready"
    assert (await serving.call(work("c")))[1].text == "ready"
    assert len(opened) == (2 if fail else 1)


async def test_an_orphaned_failed_open_is_retired_for_the_next_attempt() -> None:
    started, release = asyncio.Event(), asyncio.Event()

    class Service:
        @classmethod
        async def open(cls):
            if not started.is_set():
                started.set()
                await release.wait()
                raise ValueError("first open failed")
            return cls()

        async def use(self) -> str:
            return "ready"

    serving = host.Host({"s": Service})
    task = asyncio.create_task(serving.call(work("a")))
    await asyncio.wait_for(started.wait(), 1)
    opening = serving.instances["s", "k"]
    await serving.cancel("a")
    await task
    assert not opening.done()
    release.set()
    await asyncio.wait_for(asyncio.wait([opening]), 1)
    assert not serving.instances
    assert (await serving.call(work("b")))[1].text == "ready"


@pytest.mark.parametrize("phase", ["opening", "open", "failed"])
async def test_an_instance_cannot_run_a_request_for_another_configuration(phase: str) -> None:
    from http import HTTPStatus

    ready, release = asyncio.Event(), asyncio.Event()
    seen = []

    class Service:
        @classmethod
        async def open(cls, tenant):
            ready.set()
            await release.wait()
            if phase == "failed":
                raise ValueError("unavailable")
            return cls()

        async def use(self) -> str:
            seen.append(True)
            return "ready"

    serving = host.Host({"s": Service})
    first = asyncio.create_task(serving.call(work("a").model_copy(update={"init": {"tenant": 1}})))
    await asyncio.wait_for(ready.wait(), 1)
    if phase != "opening":
        release.set()
        await first
    second = asyncio.create_task(
        serving.call(work("b").model_copy(update={"init": {"tenant": True}}))
    )
    await asyncio.sleep(0)
    release.set()
    await first
    status, response = await second
    assert status is HTTPStatus.CONFLICT and response.error
    assert "b" not in serving.calls
    assert seen == ([] if phase == "failed" else [True])


@pytest.mark.parametrize("waiting", ["open", "async", "closed"])
async def test_drain_before_close_and_refuse_late_service_work(waiting: str) -> None:
    from http import HTTPStatus

    started, release = asyncio.Event(), asyncio.Event()
    log = []

    class Service:
        @classmethod
        async def open(cls):
            if waiting == "open":
                started.set()
                await release.wait()
            log.append("open")
            return cls()

        async def use(self) -> str:
            started.set()
            if waiting == "async":
                try:
                    await release.wait()
                finally:
                    log.append("exit")
            return "ok"

        async def close(self) -> None:
            log.append("close")

    serving = host.Host({"s": Service})
    active = asyncio.create_task(serving.call(work("first")))
    await asyncio.wait_for(started.wait(), 1)
    if waiting == "closed":
        await active
    done = serving.shutdown()
    try:
        await asyncio.sleep(0)
        status, _ = await asyncio.wait_for(serving.call(work("late")), 0.2)
    finally:
        release.set()
        await asyncio.wait_for(done, 1)
        await active
        await serving.close_instances()
    assert status is HTTPStatus.SERVICE_UNAVAILABLE
    assert log == (["open", "exit", "close"] if waiting == "async" else ["open", "close"])
    assert (await serving.call(work("after")))[0] is HTTPStatus.SERVICE_UNAVAILABLE


async def test_a_cancelled_shutdown_waiter_leaves_cleanup_running() -> None:
    started, release = asyncio.Event(), asyncio.Event()
    closed = []

    class Service:
        async def use(self) -> str:
            return "ok"

        async def close(self) -> None:
            started.set()
            await release.wait()
            closed.append(True)

    serving = host.Host({"s": Service})
    await serving.call(work("first"))
    first = serving.shutdown()
    await asyncio.wait_for(started.wait(), 1)
    first.cancel()
    release.set()
    await asyncio.wait_for(serving.shutdown(), 1)
    assert closed == [True]


async def test_closing_an_instance_waits_for_a_cancelled_synchronous_method(monkeypatch):
    import threading

    started = asyncio.Event()
    release = threading.Event()
    loop = asyncio.get_running_loop()
    log = []

    class Service:
        def use(self) -> str:
            loop.call_soon_threadsafe(started.set)
            release.wait(3)
            log.append("write")
            return "done"

        def close(self) -> None:
            log.append("close")

    monkeypatch.setattr(host, "CANCEL_GRACE_S", 0.01)
    serving = host.Host({"s": Service})
    active = asyncio.create_task(serving.call(work("first")))
    await asyncio.wait_for(started.wait(), 1)
    try:
        reply = await serving.cancel("first")
        shutdown = serving.shutdown()
        await asyncio.wait([shutdown], timeout=0.05)
        assert not shutdown.done()
        assert reply.text == "cancelling"
    finally:
        release.set()
        await active
        await serving.shutdown()
    assert log == ["write", "close"]


async def test_a_cancelled_method_marks_its_cleanup_for_storage() -> None:
    from actant.infra.sandbox.protocol import PushConfig

    started = asyncio.Event()

    class Service:
        async def use(self) -> None:
            started.set()
            await asyncio.Future()

    serving = host.Host({"s": Service}, push=PushConfig(argv=["unused"]))
    active = asyncio.create_task(serving.call(work("test")))
    await asyncio.wait_for(started.wait(), 1)
    await serving.cancel("test")
    await active
    assert serving.storage_status().pending


async def test_a_synchronous_wrapper_must_complete_its_async_method() -> None:
    observed = []

    class Service:
        async def _wrapped(self) -> str:
            observed.append(True)
            return "ok"

        def use(self):
            return self._wrapped()

    _, result = await host.Host({"s": Service}).call(work("one"))
    assert observed == [True] and result.text == "ok"


async def test_an_explicit_error_cannot_turn_into_a_terminal_success() -> None:
    from actant.infra.sandbox.protocol import CallResponse

    class Service:
        async def use(self) -> CallResponse:
            return CallResponse(error="did not complete", terminal=True, observed="wrong")

    _, result = await host.Host({"s": Service}).call(work("one"))
    assert result.error and not result.terminal
    assert result.observed is None


@pytest.mark.parametrize("stage", ["cancel", "lost", "ok"])
async def test_an_accepted_shutdown_still_stops_after_a_disconnect(stage: str) -> None:
    from unittest.mock import AsyncMock, MagicMock
    import contextlib

    started, release = asyncio.Event(), asyncio.Event()

    class Service:
        async def use(self) -> str:
            return "ready"

        async def close(self):
            started.set()
            await release.wait()

    serving = host.Host({"s": Service})
    await serving.call(work("test"))
    reader = asyncio.StreamReader()
    reader.feed_data(b"POST /v1/shutdown HTTP/1.1\r\nContent-Length: 2\r\n\r\n{}")
    reader.feed_eof()
    writer = MagicMock(spec=asyncio.StreamWriter)
    writer.drain = AsyncMock(side_effect=ConnectionResetError if stage == "lost" else None)
    connection = asyncio.create_task(serving.connection(reader, writer))
    await asyncio.wait_for(started.wait(), 1)
    if stage == "cancel":
        connection.cancel()
    release.set()
    with contextlib.suppress(asyncio.CancelledError):
        await connection
    await serving.shutdown()
    await asyncio.sleep(0)
    assert serving.stop.is_set()
    writer.close.assert_called_once()


@pytest.mark.parametrize("code", [0, 3])
async def test_shutdown_reports_its_own_storage_outcome_without_diagnostics(
    code: int, capsys
) -> None:
    import sys
    from actant.infra.sandbox.protocol import PushConfig

    script = f'import sys;sys.stderr.write("private value");sys.exit({code})'
    serving = host.Host({}, push=PushConfig(argv=[sys.executable, "-c", script]))
    reader = asyncio.StreamReader()
    reader.feed_eof()
    _, response, _ = await serving.handle(b"POST /v1/shutdown HTTP/1.1\r\n\r\n", reader)
    assert "private" not in capsys.readouterr().err
    assert response.storage
    assert response.storage.last_attempt_at is not None
    assert response.storage.pending == bool(code)
    assert "private" not in response.to_json().decode()


async def test_pending_periodic_work_is_covered_by_the_final_push(monkeypatch) -> None:
    from actant.infra.sandbox.protocol import PushConfig

    pushed = []

    async def push(config):
        pushed.append(True)

    serving = host.Host({}, push=PushConfig(argv=["unused"]))
    monkeypatch.setattr(serving, "_run_push", push)
    serving._push_due.set()
    pusher = asyncio.create_task(serving.pusher())
    try:
        await serving.shutdown()
        await asyncio.wait([pusher], timeout=0.1)
        assert pusher.done() and pushed == [True]
    finally:
        pusher.cancel()
        await asyncio.gather(pusher, return_exceptions=True)
