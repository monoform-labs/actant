"""Services: schema from a plain class, and identical results in-process and over a host."""

from __future__ import annotations

import asyncio
import base64
import json
import os
import time
import uuid
from collections.abc import AsyncIterator
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast
from urllib.parse import urlsplit

import pytest

from actant.infra.blocks import InlineImageBlock
from actant.infra.sandbox.local import launch_host
from actant.infra.sandbox import Endpoint, LocalSandbox, LocalSandboxProvider, SandboxSpec
from actant.infra.sandbox import LocalRunner, RemoteRunner, SandboxRunner, call_host
from actant.infra.sandbox import host
from actant.infra.sandbox.protocol import (
    CallResponse,
    Header,
    HostConfig,
    Route,
)
from actant.tools import tool_schemas, tools
from actant.tools.service import to_tool_result
from actant.core import JSONObject
from actant.tools.base import CallContext, MetadataKey, ToolResult
from service_fixtures import Counter, Stages

if TYPE_CHECKING:
    from some_module_that_only_type_checkers_see import Thing  # noqa: F401

TESTS = str(Path(__file__).parent / "infra")  # service_fixtures lives with the infra tests
SERVICES = {"counter": "service_fixtures:Counter", "stages": "service_fixtures:Stages"}


def _ctx(sandbox: LocalSandbox | None = None, thread: str = "t") -> CallContext:
    return CallContext("a", thread, "r", uuid.uuid4().hex, "turn", sandbox=sandbox)


class Base:
    async def inherited(self, flag: bool = False) -> str:
        """From the base."""
        return str(flag)

    async def close(self) -> None: ...


class Sample(Base):
    @classmethod
    async def open(cls) -> Sample:
        return cls()

    async def search(self, query: str, limit: int = 5, tag: str | None = None) -> Thing:
        """Find things.

        More detail."""
        raise NotImplementedError

    async def _private(self) -> str:
        return ""

    def sync_helper(self, x: int) -> int:
        return x

    @staticmethod
    async def static(x: int) -> int:
        return x


def test_schema_comes_from_the_signature_without_self() -> None:
    schemas: dict[str, Any] = {
        s["function"]["name"]: s["function"]  # pyright: ignore[reportIndexIssue]
        for s in tool_schemas(Sample)
    }
    assert list(schemas) == ["inherited", "search", "sync_helper"]
    search = schemas["search"]
    assert search["description"] == "Find things.\n\nMore detail."
    params = search["parameters"]
    assert params["required"] == ["query"]
    assert set(params["properties"]) == {"query", "limit", "tag"}
    assert params["properties"]["limit"]["default"] == 5
    assert {"type": "null"} in params["properties"]["tag"]["anyOf"]
    assert params["additionalProperties"] is False
    assert schemas["inherited"]["description"] == "From the base."


def test_unannotated_parameters_are_rejected() -> None:
    class Bad:
        async def go(self, x) -> str:  # pyright: ignore[reportMissingParameterType]
            return x

    with pytest.raises(TypeError, match="needs a type"):
        tool_schemas(Bad)


async def test_invalid_arguments_fail_at_build() -> None:
    (bump,) = [t for t in tools(Counter, LocalRunner(Counter())) if t.name == "bump"]
    with pytest.raises(ValueError, match="Invalid arguments"):
        await bump.build({"by": "many"}, _ctx())


@pytest.fixture
async def sandbox(tmp_path: Path) -> AsyncIterator[LocalSandbox]:
    provider = LocalSandboxProvider(tmp_path)
    spec = SandboxSpec(
        services=SERVICES,
        env={"PYTHONPATH": TESTS, "SERVICE_KEY": "k"},
        scrub_env=("SERVICE_KEY",),
    )
    opened = await provider.open(spec, sandbox_id="t")
    assert isinstance(opened, LocalSandbox)
    yield opened
    await opened.close()


async def _call(
    runner: object, method: str, ctx: CallContext | None = None, **args: object
) -> ToolResult:
    (tool,) = [t for t in tools(Counter, runner) if t.name == method]  # pyright: ignore[reportArgumentType]
    ctx = ctx or _ctx()
    return await (await tool.build(cast(JSONObject, args), ctx)).execute()


async def test_local_and_remote_runners_give_identical_results(
    sandbox: LocalSandbox, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    endpoint = await sandbox.endpoint()
    assert endpoint is not None
    monkeypatch.chdir(sandbox.root)
    local = LocalRunner(Counter())
    remote = RemoteRunner(endpoint, "counter", key="k1")
    for method, args in [
        ("bump", {"by": 2}),
        ("length", {"text": "hello"}),
        ("fail", {}),
    ]:
        mine, theirs = await _call(local, method, **args), await _call(remote, method, **args)
        assert mine.output == theirs.output and mine.content_blocks == theirs.content_blocks
        assert (mine.error is None) == (theirs.error is None)
        if mine.error:
            assert theirs.error and theirs.error.startswith("ValueError: no good")

    # Paths name files in the host's working directory (the sandbox root); a non-image is dropped.
    (sandbox.root / "secret.txt").write_text("key")
    mine = await _call(local, "picture", size=10, as_file=True)
    theirs = await _call(remote, "picture", size=10, as_file=True)
    assert mine.output == theirs.output and "dropped secret.txt" in str(theirs.output)
    assert theirs.content_blocks and len(theirs.content_blocks) == 3
    image = theirs.content_blocks[2]
    assert isinstance(image, InlineImageBlock) and image.source.media_type == "image/png"


async def test_instances_are_per_key_opened_once_and_calls_run_in_parallel(
    sandbox: LocalSandbox,
) -> None:
    endpoint = await sandbox.endpoint()
    assert endpoint is not None
    a = RemoteRunner(endpoint, "counter", key="a", init={"start": 10})
    b = RemoteRunner(endpoint, "counter", key="b")
    # Two first calls on one key race; both must land on one instance.
    first = await asyncio.gather(_call(a, "bump"), _call(a, "bump"))
    assert sorted(json.loads(str(r.output))["count"] for r in first) == [11, 12]
    assert json.loads(str((await _call(b, "bump")).output)) == {"count": 1}
    assert (await _call(a, "opens")).output == "2"

    started = time.monotonic()
    await asyncio.gather(*[_call(a, "wait", seconds=0.5) for _ in range(5)])
    assert time.monotonic() - started < 2


async def test_sync_methods_run_in_threads_over_kept_alive_connections(
    sandbox: LocalSandbox,
) -> None:
    endpoint = await sandbox.endpoint()
    assert endpoint is not None
    runner = RemoteRunner(endpoint, "counter", key="threads")
    started = time.monotonic()
    blocked = asyncio.gather(*[_call(runner, "block", seconds=0.5) for _ in range(5)])
    await asyncio.sleep(0.1)
    assert (await _call(runner, "length", text="abc")).output == "3"
    assert time.monotonic() - started < 0.4  # the loop was free while threads blocked
    assert [r.output for r in await blocked] == ["blocked"] * 5
    assert time.monotonic() - started < 2

    assert (await _call(runner, "length", text="a")).output == "1"
    assert (await _call(runner, "length", text="bb")).output == "2"


async def test_one_hundred_async_calls_do_not_queue_on_the_default_thread_pool(
    sandbox: LocalSandbox,
) -> None:
    endpoint = await sandbox.endpoint()
    assert endpoint is not None
    runner = RemoteRunner(endpoint, "counter", key="hundred")
    started = time.monotonic()
    replies = await asyncio.gather(*(_call(runner, "wait", seconds=0.5) for _ in range(100)))
    assert all(reply.error is None for reply in replies)
    # 100 calls of 0.5 s each: serialised on one thread that is 50 s, on the default pool
    # of 40 it is ~1.5 s. The bar is generous because it is wall clock on a shared runner —
    # it fails on queueing, not on a slow machine.
    assert time.monotonic() - started < 10


async def test_a_connection_lost_after_the_request_is_sent_is_an_error_not_a_retry(
    sandbox: LocalSandbox,
) -> None:
    endpoint = await sandbox.endpoint()
    assert endpoint is not None
    target = urlsplit(endpoint.url)
    drop = asyncio.Event()

    async def relay(client_reader: asyncio.StreamReader, client: asyncio.StreamWriter) -> None:
        """Forward to the host; while ``drop`` is set, swallow the reply and hang up."""
        host_reader, upstream = await asyncio.open_connection(target.hostname, target.port)

        async def pump(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
            while data := await reader.read(65536):
                if writer is client and drop.is_set():
                    drop.clear()
                    break
                writer.write(data)
                await writer.drain()
            writer.close()
            (upstream if writer is client else client).close()

        await asyncio.gather(
            pump(client_reader, upstream), pump(host_reader, client), return_exceptions=True
        )

    server = await asyncio.start_server(relay, "127.0.0.1", 0)
    port = server.sockets[0].getsockname()[1]
    try:
        relayed = RemoteRunner(
            Endpoint(f"http://127.0.0.1:{port}", endpoint.headers), "counter", key="once"
        )
        assert (await _call(relayed, "length", text="warm")).output == "4"  # pools a connection
        drop.set()
        lost = await relayed.call("bump", {})
        assert lost.unanswered and lost.error and "may have run" in lost.error
        direct = await call_host(endpoint, "counter", "bump", {}, key="once")
        assert json.loads(direct.text) == {"count": 2}  # the lost call ran exactly once
    finally:
        server.close()


async def test_close_stops_the_host_gracefully(tmp_path: Path) -> None:
    provider = LocalSandboxProvider(tmp_path)
    opened = await provider.open(
        SandboxSpec(services=SERVICES, env={"PYTHONPATH": TESTS}), sandbox_id="t"
    )
    assert isinstance(opened, LocalSandbox)
    endpoint = await opened.endpoint()
    assert endpoint is not None
    await call_host(endpoint, "counter", "bump", {"by": 3}, key="k")
    await opened.close()  # SIGTERM
    assert (opened.root / "closed-at-3").exists()


async def test_close_stops_children_holding_the_hosts_stdout(tmp_path: Path) -> None:
    provider = LocalSandboxProvider(tmp_path)
    opened = await provider.open(
        SandboxSpec(services=SERVICES, env={"PYTHONPATH": TESTS}), sandbox_id="t"
    )
    assert isinstance(opened, LocalSandbox)
    endpoint = await opened.endpoint()
    assert endpoint is not None
    child = json.loads((await call_host(endpoint, "counter", "spawn", {}, key="k")).text)
    await asyncio.wait_for(opened.close(), 15)  # hung on the child's open pipe before
    await asyncio.sleep(0.2)
    with pytest.raises(ProcessLookupError):
        os.kill(child, 0)


async def test_sandbox_runner_uses_the_thread_sandbox(sandbox: LocalSandbox) -> None:
    runner = SandboxRunner("counter", init={"start": 5})
    (bump,) = [t for t in tools(Counter, runner) if t.name == "bump"]
    assert bump.needs_sandbox
    result = await _call(runner, "bump", _ctx(sandbox, thread="x"))
    assert json.loads(str(result.output)) == {"count": 6}
    failed = await _call(runner, "bump", _ctx(None))
    assert failed.error and "serves no services" in failed.error
    # Orchestration code calls the same runner directly, no model or context involved.
    direct = await runner.call("bump", {"by": 2}, key="x", sandbox=sandbox)
    assert json.loads(direct.text) == {"count": 8}


async def test_sandbox_runners_share_a_client_they_leave_open(sandbox: LocalSandbox) -> None:
    import httpx

    async with httpx.AsyncClient(trust_env=False) as client:
        for count in (1, 2):
            async with SandboxRunner("counter", client=client) as runner:
                response = await runner.call("bump", {}, key="shared", sandbox=sandbox)
            assert json.loads(response.text) == {"count": count}
        assert not client.is_closed


async def test_a_terminal_result_ends_the_run_and_an_error_never_does() -> None:
    class Reported:
        text, images, terminal = "wrote it", [], True

    async def result(response: CallResponse) -> ToolResult:
        return await to_tool_result(response, thread_id="t", store=None)

    response = CallResponse.model_validate_json(host.encode_output(Reported()).to_json())
    assert response.terminal
    assert (await result(response)).metadata[MetadataKey.TERMINAL] is True
    assert not host.encode_output("plain text").terminal
    assert MetadataKey.TERMINAL not in (await result(CallResponse(text="ok"))).metadata
    failed = await result(CallResponse(error="boom", terminal=True))
    assert failed.error and MetadataKey.TERMINAL not in failed.metadata


async def test_arguments_arrive_as_the_annotated_types_and_bytes_must_be_images(
    sandbox: LocalSandbox,
) -> None:
    endpoint = await sandbox.endpoint()
    assert endpoint is not None
    for runner in (LocalRunner(Counter()), RemoteRunner(endpoint, "counter", key="types")):
        box = {"width": 2, "height": 3}
        assert (await _call(runner, "area", box=box, unit="cm")).output == "Box 6 cm"
        dropped = await _call(runner, "raw", data="not an image")
        assert "dropped image-0" in str(dropped.output) and not dropped.content_blocks
    # The host validates too, for callers that skip ``build``.
    bad = await call_host(endpoint, "counter", "area", {"box": {"width": 1}}, key="types")
    assert bad.error and "ValidationError" in bad.error


async def test_sandbox_runner_refreshes_a_rejected_credential_once(sandbox: LocalSandbox) -> None:
    good = await sandbox.endpoint()
    assert good is not None

    class Rotating:
        refreshes = 0

        async def endpoint(self, *, refresh: bool = False) -> Endpoint:
            assert good is not None
            if refresh:
                Rotating.refreshes += 1
            return good if Rotating.refreshes else Endpoint(good.url, {Header.AUTHORIZATION: "x"})

    stale = cast(LocalSandbox, Rotating())
    result = await _call(SandboxRunner("counter"), "bump", _ctx(stale))
    assert json.loads(str(result.output)) == {"count": 1} and Rotating.refreshes == 1
    await _call(SandboxRunner("counter"), "bump", _ctx(stale))
    assert Rotating.refreshes == 1


async def test_bad_token_unknown_method_and_host_survives_errors(sandbox: LocalSandbox) -> None:
    endpoint = await sandbox.endpoint()
    assert endpoint is not None
    wrong = Endpoint(endpoint.url, {Header.AUTHORIZATION: "Bearer nope"})
    denied = await call_host(wrong, "counter", "bump", {}, key="k")
    assert denied.error and "bearer" in denied.error
    unknown = await call_host(endpoint, "counter", "__init__", {}, key="k")
    assert unknown.error and "unknown service method" in unknown.error
    assert (await call_host(endpoint, "counter", "fail", {}, key="k")).error
    body = json.dumps({"service": "counter", "key": "k", "method": ["bump"]}).encode()
    status, _ = await asyncio.to_thread(host.post, endpoint, Route.CALL, body, 30)
    assert status == 400
    ok = await call_host(endpoint, "counter", "length", {"text": "ok"}, key="k")
    assert ok.text == "2"
    assert "Bearer" not in repr(endpoint)


async def test_services_on_one_host_are_separate_by_name(sandbox: LocalSandbox) -> None:
    endpoint = await sandbox.endpoint()
    assert endpoint is not None
    bumped = await call_host(endpoint, "counter", "bump", {}, key="k")
    assert json.loads(bumped.text) == {"count": 1}
    staged = await call_host(endpoint, "stages", "advance", {}, key="k")
    assert staged.text == "stage 1"
    assert [t.name for t in tools(Stages, RemoteRunner(endpoint, "stages", key="k"))] == [
        "advance"
    ]
    # A service serves only its own methods; an unknown name is refused.
    crossed = await call_host(endpoint, "stages", "bump", {}, key="k")
    assert crossed.error and "unknown service method" in crossed.error
    missing = await call_host(endpoint, "nope", "bump", {}, key="k")
    assert missing.error and "unknown service" in missing.error


async def test_large_arguments_and_images_round_trip(sandbox: LocalSandbox) -> None:
    endpoint = await sandbox.endpoint()
    assert endpoint is not None
    runner = RemoteRunner(endpoint, "counter", key="big")
    text = "x" * (2 * 1024 * 1024)
    assert (await _call(runner, "length", text=text)).output == str(len(text))
    result = await _call(runner, "picture", size=5 * 1024 * 1024)
    assert result.content_blocks
    image = result.content_blocks[2]
    assert isinstance(image, InlineImageBlock)
    data = base64.b64decode(image.source.data)
    assert len(data) == 5 * 1024 * 1024 + 8 and data.startswith(b"\x89PNG")


async def test_script_env_scrubs_what_the_host_keeps(sandbox: LocalSandbox) -> None:
    endpoint = await sandbox.endpoint()
    assert endpoint is not None
    runner = RemoteRunner(endpoint, "counter", key="env")
    result = json.loads(str((await _call(runner, "env", name="SERVICE_KEY")).output))
    assert result == {"host": "k", "script": None}
    token = json.loads(str((await _call(runner, "env", name=host.TOKEN_ENV)).output))
    assert token == {"host": None, "script": None}
    ran = await sandbox.exec(["sh", "-c", "echo ${SERVICE_KEY:-gone}"], timeout=10)
    assert ran.stdout.strip() == "gone"


async def test_attach_reuses_the_running_host_and_close_stops_it(tmp_path: Path) -> None:
    provider = LocalSandboxProvider(tmp_path)
    spec = SandboxSpec(services=SERVICES, env={"PYTHONPATH": TESTS})
    opened = await provider.open(spec, sandbox_id="t")
    try:
        attached = await provider.attach(spec, opened.id)
        endpoint = await opened.endpoint()
        assert endpoint is not None and await attached.endpoint() == endpoint
        await _call(RemoteRunner(endpoint, "counter", key="k"), "bump")
    finally:
        await opened.close()
    restarted = await provider.attach(spec, opened.id)
    try:
        assert await restarted.endpoint() != await opened.endpoint()
    finally:
        await restarted.close()


async def test_shutdown_closes_instances_and_exits(tmp_path: Path) -> None:
    process, port = await launch_host(
        HostConfig(services={"counter": "service_fixtures:Counter"}, bind="127.0.0.1"),
        cwd=tmp_path,
        env={"PYTHONPATH": TESTS, "PATH": "/usr/bin:/bin"},
    )
    endpoint = Endpoint(f"http://127.0.0.1:{port}")
    await call_host(endpoint, "counter", "bump", {"by": 2}, key="k")
    status, _ = await asyncio.to_thread(host.post, endpoint, Route.SHUTDOWN, b"{}", 30)
    assert status == 200 and (tmp_path / "closed-at-2").exists()
    assert await asyncio.wait_for(process.wait(), 10) == 0
