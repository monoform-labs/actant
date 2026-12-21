"""A transport failure or unexpected HTTP response cannot stand in for a result."""

from __future__ import annotations

import asyncio
import json
from typing import cast

import httpx
import pytest

from actant.infra.sandbox import Endpoint, service, Sandbox
from actant.infra.sandbox.protocol import CallRequest, CallResponse, Route

TARGET = Endpoint("https://private.invalid/credential")
CALL = CallRequest(service="a", key="k", method="work", call_id="c")


@pytest.mark.parametrize(
    ("status", "body"),
    [
        (200, b"{}"),
        (200, b"private failure"),
        (200, b'{"text":"a","images":[],"terminal":true,"error":null,"error":"private"}'),
        (200, b'{"text":"a","images":[],"terminal":"true","error":null}'),
        (200, CallResponse(error="private", terminal=True).to_json()),
        (200, CallResponse(text="private", observed="wrong").to_json()),
        (401, CallResponse(text="private").to_json()),
        (401, b"private failure"),
        (404, CallResponse(text="private").to_json()),
        (503, CallResponse(error="private").to_json()),
        (307, CallResponse(text="private").to_json()),
    ],
)
async def test_unknown_response_never_confirms_or_retries(status: int, body: bytes) -> None:
    sent: list[str] = []

    async def reply(request: httpx.Request) -> httpx.Response:
        sent.append(request.url.path)
        return httpx.Response(status, content=body, headers={"Location": "https://other.invalid"})

    async with httpx.AsyncClient(
        transport=httpx.MockTransport(reply), follow_redirects=True
    ) as client:
        code, response = await service._post(TARGET, CALL, 1, client)
    assert sent == ["/credential/v1/call"]
    assert code is None
    assert response.error and "may have run" in response.error
    assert "private" not in response.error
    assert response.uncertain


async def test_lost_connection_reports_no_credentials_or_transport_details() -> None:
    sent: list[str] = []

    async def drop(request: httpx.Request) -> httpx.Response:
        sent.append(request.url.path)
        raise httpx.ReadError("private details")

    async with httpx.AsyncClient(transport=httpx.MockTransport(drop)) as client:
        code, response = await service._post(TARGET, CALL, 1, client)
    assert sent == ["/credential" + Route.CALL, "/credential" + Route.CANCEL]
    assert code is None
    assert response.error and "private" not in response.error
    assert response.uncertain


class Rotating:
    def __init__(self) -> None:
        self.refreshes = 0

    async def endpoint(self, *, refresh: bool = False) -> Endpoint:
        if refresh:
            self.refreshes += 1
        return TARGET


@pytest.mark.parametrize(
    "failure", ["lost", "cancelled", "missing", "mismatch", "legacy", "success"]
)
async def test_observation_never_starts_or_cancels_work_even_on_refresh(failure: str) -> None:
    sent = []
    args = {"n": [1]}
    setup = {"a": [2]}
    original = CallRequest(
        service="a", key="k", method="work", args={"n": [1]}, init={"a": [2]}, call_id="c"
    )
    rotating = Rotating()

    async def reply(request: httpx.Request) -> httpx.Response:
        sent.append((request.url.path, request.content))
        if len(sent) == 1:
            args["n"].append(3)
            setup["a"].append(4)
            return httpx.Response(
                401, content=CallResponse(error="bad or missing bearer token").to_json()
            )
        if failure == "cancelled":
            raise asyncio.CancelledError
        if failure == "lost":
            raise httpx.ReadError("lost")
        if failure == "missing":
            return httpx.Response(410, content=CallResponse(error="missing").to_json())
        digest = {"success": original.fingerprint(), "mismatch": CALL.fingerprint()}.get(failure)
        return httpx.Response(200, content=CallResponse(text="done", observed=digest).to_json())

    async with httpx.AsyncClient(transport=httpx.MockTransport(reply)) as client:
        runner = service.SandboxRunner("a", setup, client=client)
        waiting = runner.resume(
            "work", args, key="k", sandbox=cast(Sandbox, rotating), call_id="c"
        )
        if failure == "cancelled":
            with pytest.raises(asyncio.CancelledError):
                await waiting
        else:
            result = await waiting
            assert result.uncertain == (failure != "success")
            assert result.text == ("done" if failure == "success" else "")
    assert rotating.refreshes == 1
    assert sent == [("/credential/v1/resume", sent[0][1])] * 2
    assert json.loads(sent[0][1]) == {"call_id": "c", "fingerprint": original.fingerprint()}


async def test_bad_auth_body_does_not_resubmit_a_call() -> None:
    sent = []

    async def reply(request: httpx.Request) -> httpx.Response:
        sent.append(request.url.path)
        return httpx.Response(401, content=CallResponse(error="other reason").to_json())

    rotating = Rotating()
    async with httpx.AsyncClient(transport=httpx.MockTransport(reply)) as client:
        runner = service.SandboxRunner("a", client=client)
        result = await runner.call(
            "work", {}, key="k", sandbox=cast(Sandbox, rotating), call_id="c"
        )
    assert not rotating.refreshes
    assert result.uncertain
    assert sent == ["/credential/v1/call"]


def test_pooled_blocking_transport_cannot_repeat_an_ambiguous_send(monkeypatch) -> None:
    import time
    from actant.infra.sandbox import host

    sent = []

    class Connection:
        sock = None

        def __init__(self, *args, **kwargs):
            self.sock = self

        def settimeout(self, timeout):
            pass

        def request(self, verb, path, body, headers):
            sent.append(body)
            raise OSError("write outcome unknown")

        def close(self):
            self.sock = None

    pooled = Connection()
    monkeypatch.setattr(
        host, "_idle", {("https", "private.invalid"): [(pooled, time.monotonic())]}
    )
    monkeypatch.setattr(host, "HTTPSConnection", Connection)
    monkeypatch.setattr(host.select, "select", lambda *args: ([], [], []))
    with pytest.raises(OSError):
        host.post(TARGET, Route.CALL, b"work", 1)
    assert pooled.sock is None and sent == [b"work"]
