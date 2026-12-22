"""Opening, stopping and closing what a host serves, with calls still using it."""

from __future__ import annotations

import asyncio
import threading
from http import HTTPStatus
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

import httpx
import pytest

from actant.infra.sandbox import (
    Endpoint,
    LocalSandboxProvider,
    SandboxSpec,
    host,
    processes,
    service,
)
from actant.infra.sandbox.protocol import (
    CallRequest,
    CallResponse,
    PushConfig,
    Route,
    ServiceConfig,
)
from actant.infra.sandbox.registry import SandboxRegistry
from actant.runtime.stores import RuntimeStores


def _use(call_id: str) -> CallRequest:
    return CallRequest(service="s", key="k", method="use", call_id=call_id)


@pytest.mark.parametrize("fails", [False, True])
async def test_a_cancelled_call_leaves_the_open_it_shares_running(fails: bool) -> None:
    started, release = asyncio.Event(), asyncio.Event()
    opens: list[str] = []

    class Service:
        @classmethod
        async def open(cls) -> Service:
            opens.append("open")
            started.set()
            await release.wait()
            if fails and len(opens) == 1:
                raise ValueError("no room")
            return cls()

        async def use(self) -> str:
            return "used"

    serving = host.Host({"s": Service})
    first = asyncio.create_task(serving.call(_use("a")))
    await asyncio.wait_for(started.wait(), 1)
    second = asyncio.create_task(serving.call(_use("b")))
    await asyncio.sleep(0.01)
    await serving.cancel("a")
    await first
    release.set()
    reply = (await asyncio.wait_for(second, 1))[1]
    assert "no room" in (reply.error or "") if fails else reply.text == "used"
    assert (await serving.call(_use("c")))[1].text == "used"
    assert len(opens) == (2 if fails else 1)


async def test_an_instance_closes_after_the_thread_still_using_it() -> None:
    started, release = asyncio.Event(), threading.Event()
    loop, log = asyncio.get_running_loop(), []

    class Service:
        def use(self) -> None:
            loop.call_soon_threadsafe(started.set)
            release.wait(5)
            log.append("write")

        def close(self) -> None:
            log.append("close")

    serving = host.Host({"s": Service})
    call = asyncio.create_task(serving.call(_use("a")))
    await asyncio.wait_for(started.wait(), 1)
    host_cancel = asyncio.create_task(serving.cancel("a"))
    await asyncio.sleep(0.01)
    closing = serving.shutdown()  # stops the call a second time
    await asyncio.sleep(0.05)
    assert not closing.done() and log == []
    release.set()
    await asyncio.gather(closing, host_cancel, call)
    assert log == ["write", "close"]


async def test_a_thread_that_never_ends_does_not_hold_up_the_final_push(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(host, "CANCEL_GRACE_S", 0.05)
    started, release = asyncio.Event(), threading.Event()
    loop, pushed = asyncio.get_running_loop(), []

    class Service:
        def use(self) -> None:
            loop.call_soon_threadsafe(started.set)
            release.wait(5)

    async def push(_: PushConfig) -> None:
        pushed.append(True)

    serving = host.Host({"s": Service}, push=PushConfig(argv=["unused"]))
    monkeypatch.setattr(serving, "_run_push", push)
    call = asyncio.create_task(serving.call(_use("a")))
    await asyncio.wait_for(started.wait(), 1)
    try:
        await asyncio.wait_for(serving.shutdown(), 1)
        assert pushed == [True]
    finally:
        release.set()
        await call


async def test_a_plain_method_that_returns_an_awaitable_is_awaited() -> None:
    class Service:
        async def _work(self) -> str:
            return "done"

        def use(self):  # noqa: ANN202
            return self._work()

    assert (await host.Host({"s": Service}).call(_use("a")))[1].text == "done"


async def test_a_response_passed_on_keeps_its_error_and_never_ends_the_run() -> None:
    class Service:
        async def use(self) -> CallResponse:
            return CallResponse(error="it broke", terminal=True)

    reply = (await host.Host({"s": Service}).call(_use("a")))[1]
    assert (reply.error, reply.terminal) == ("it broke", False)


@pytest.mark.parametrize("code", [0, 3])
async def test_a_shutdown_says_whether_its_last_push_worked_and_stops_unheard(code: int) -> None:
    serving = host.Host({}, push=PushConfig(argv=["sh", "-c", f"exit {code}"]))
    request = f"POST {Route.SHUTDOWN} HTTP/1.1\r\n\r\n".encode()
    reader = asyncio.StreamReader()
    reader.feed_data(request)
    reader.feed_eof()
    writer = MagicMock(spec=asyncio.StreamWriter)
    writer.drain = AsyncMock(side_effect=ConnectionResetError)  # nobody reads the reply
    await serving.connection(reader, writer)
    assert serving.stop.is_set()

    _, reply, _ = await serving.handle(request, reader)
    assert reply.storage is not None and reply.storage.pending is bool(code)


@pytest.mark.parametrize("body", [b"<html>bad gateway</html>", b"{}"])
async def test_a_proxys_answer_is_an_error_and_an_unread_call_is_stopped(body: bytes) -> None:
    asked: list[str] = []

    async def proxy(request: httpx.Request) -> httpx.Response:
        asked.append(request.url.path)
        return httpx.Response(HTTPStatus.BAD_GATEWAY, content=body)

    async with httpx.AsyncClient(transport=httpx.MockTransport(proxy)) as client:
        _, reply = await service._post(Endpoint("http://host"), _use("a"), 5, client)
    assert reply.error is not None and "502" in reply.error
    assert asked == ([Route.CALL] if body == b"{}" else [Route.CALL, Route.CANCEL])


async def test_callers_at_once_share_one_local_host(tmp_path: Path) -> None:
    provider = LocalSandboxProvider(tmp_path)
    spec = SandboxSpec(
        services={"counter": "service_fixtures:Counter"},
        env={"PYTHONPATH": str(Path(__file__).parent)},
    )
    opened = await asyncio.gather(*(provider.open(spec, sandbox_id="t") for _ in range(4)))
    try:
        assert len({(await sandbox.endpoint()).url for sandbox in opened}) == 1  # pyright: ignore
    finally:
        await opened[0].close()


async def test_a_sandbox_closed_while_another_worker_opens_it_is_not_left_running(
    stores: RuntimeStores,
) -> None:
    opening, go = asyncio.Event(), asyncio.Event()
    opened = MagicMock(id="sb-1", close=AsyncMock())

    async def open(*_: object, **__: object) -> object:
        opening.set()
        await go.wait()
        return opened

    provider = MagicMock(open=open, attach=AsyncMock(side_effect=KeyError("none")))
    one, other = (SandboxRegistry({"local": provider}, stores.sandboxes) for _ in range(2))
    first = asyncio.create_task(one.open("t", SandboxSpec(backend="local")))
    await asyncio.wait_for(opening.wait(), 5)
    await other.close("t")
    go.set()
    with pytest.raises(KeyError, match="closed"):
        await first
    opened.close.assert_awaited_once()
    assert await stores.sandboxes.get("t") is None


async def test_a_worker_that_cannot_start_does_not_stop_the_hosts_last_push() -> None:
    placed = {"s": ServiceConfig(path="x:y", processes=1)}
    push = PushConfig(argv=["true"], interval_s=9, timeout_s=5)
    serving = host.Host({"s": object}, placed=placed, push=push)
    serving.push_now = AsyncMock()

    async def fails() -> processes.Worker:
        await asyncio.sleep(0.1)
        raise OSError("too many open files")

    slot = serving.workers["s"].slots[0]
    slot._start = fails
    starting = asyncio.create_task(slot.worker())
    await asyncio.sleep(0.02)
    await serving.shutdown()
    assert await starting is None
    serving.push_now.assert_awaited()
