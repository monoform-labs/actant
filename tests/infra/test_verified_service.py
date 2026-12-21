"""Act on validated values only, even when the implementation changes on the host."""

import asyncio
import json
from http import HTTPStatus

import pytest

from actant.infra.sandbox import host
from actant.infra.sandbox.protocol import CallRequest, wire_digest


class Counter:
    calls = 0

    async def add(self, n: int) -> int:
        Counter.calls += 1
        return n + 1


@pytest.mark.parametrize("expected", [1, True, 5, None])
async def test_host_verifies_values_after_its_own_validation(expected) -> None:
    Counter.calls = 0
    serving = host.Host({"s": Counter})
    call = CallRequest(service="s", key="k", method="add", args={"n": "1"}, call_id="op")
    request = call.model_dump()
    if expected is not None:
        request["expected_arguments"] = wire_digest({"n": expected})
    body = json.dumps({"request": request}).encode()
    # An old dispatcher that routes this envelope as an ordinary call must decline it.
    assert (await serving.route(body))[0] == HTTPStatus.BAD_REQUEST
    reader = asyncio.StreamReader()
    reader.feed_data(body)
    reader.feed_eof()
    head = f"POST /v1/verified HTTP/1.1\r\nContent-Length: {len(body)}\r\n\r\n".encode()
    status, result, _ = await serving.handle(head, reader)
    if expected is None:
        assert status is HTTPStatus.BAD_REQUEST and not serving.calls
    else:
        assert status is HTTPStatus.OK
        assert result.observed == wire_digest(request)
        if type(expected) is int and expected == 1:
            assert result.text == "2" and Counter.calls == 1
        else:
            assert result.error and Counter.calls == 0


@pytest.mark.parametrize("extra", ['"call_id":"other"', '"args":{}', '"extra":"field"'])
async def test_ambiguous_requests_are_rejected_before_creating_a_task(extra: str) -> None:
    serving = host.Host({"s": Counter})
    call = CallRequest(service="s", key="k", method="add", args={"n": 1}, call_id="private")
    body = ("{" + extra + "," + call.model_dump_json()[1:]).encode()
    status, result = await serving.route(body)
    assert status is HTTPStatus.BAD_REQUEST
    assert result.error and "private" not in result.error
    assert not serving.calls
