"""ModalSandboxProvider against a fake ``modal`` module: what it asks Modal for."""

from __future__ import annotations

import asyncio
import importlib
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any

import pytest

from actant.infra.sandbox import Endpoint, SandboxSpec
from actant.infra.sandbox import host
from actant.infra.sandbox.base import Location, Mount
from actant.infra.sandbox.protocol import (
    Header,
    HostConfig,
    Route,
)
from actant.infra.sandbox.modal import (
    DISK_PATH,
    ModalSandbox,
    ModalSandboxProvider,
)


class _Aio:
    def __init__(self, fn: Any) -> None:
        self.aio = fn


def _async(value: Any) -> Any:
    async def fn(*_: Any, **__: Any) -> Any:
        return value

    return fn


@dataclass(frozen=True)
class _Probe:
    tcp: int | None = None


class _FakeModal:
    def __init__(
        self, *, ready_error: Exception | None = None, exit_code: int | None = None
    ) -> None:
        self.created: tuple[tuple[str, ...], dict[str, Any]] = ((), {})
        self.execs: list[tuple[tuple[str, ...], dict[str, Any]]] = []
        self.tokens: list[int] = []
        self.terminated = False
        fake = self

        async def exec_(*argv: str, **kwargs: Any) -> Any:
            fake.execs.append((argv, kwargs))
            return SimpleNamespace(
                stdout=SimpleNamespace(read=_Aio(_async(""))),
                stderr=SimpleNamespace(read=_Aio(_async(""))),
                wait=_Aio(_async(0)),
            )

        async def wait_until_ready(timeout: int) -> None:
            del timeout
            if ready_error is not None:
                raise ready_error

        async def create_connect_token(port: int) -> Any:
            fake.tokens.append(port)
            return SimpleNamespace(url="https://sb.modal.host", token=f"tok{len(fake.tokens)}")

        async def terminate() -> None:
            fake.terminated = True

        self.sandbox = SimpleNamespace(
            object_id="sb-1",
            exec=_Aio(exec_),
            poll=_Aio(_async(exit_code)),
            wait_until_ready=_Aio(wait_until_ready),
            create_connect_token=_Aio(create_connect_token),
            stderr=SimpleNamespace(read=_Aio(_async("import failed: no module pkg"))),
            terminate=_Aio(terminate),
            wait=_Aio(_async(None)),
        )

        async def create(*args: str, **kwargs: Any) -> Any:
            fake.created = (args, kwargs)
            return fake.sandbox

        self.exception = SimpleNamespace(NotFoundError=type("NotFoundError", (Exception,), {}))
        self.App = SimpleNamespace(lookup=_Aio(_async("app")))
        self.Sandbox = SimpleNamespace(create=_Aio(create), from_id=_Aio(_async(self.sandbox)))
        self.Secret = SimpleNamespace(
            from_name=lambda name: f"secret:{name}", from_dict=lambda env: ("dict", env)
        )
        self.CloudBucketMount = lambda bucket, **kw: ("mount", bucket, kw)
        self.Probe = SimpleNamespace(with_tcp=lambda port: _Probe(tcp=port))
        self.OutboundPolicy = lambda routes: routes
        self.OutboundRoute = SimpleNamespace(
            tls=lambda domains: ("tls", domains),
            any=lambda: SimpleNamespace(block=lambda: "block the rest"),
        )


@pytest.fixture
def provider() -> ModalSandboxProvider:
    return ModalSandboxProvider(
        app_name="app",
        endpoint_url="https://r2.example",
        secret_name="r2",
    )


def _use(monkeypatch: pytest.MonkeyPatch, fake: _FakeModal) -> None:
    real = importlib.import_module
    monkeypatch.setattr(
        importlib, "import_module", lambda name, *a: fake if name == "modal" else real(name, *a)
    )


async def test_by_default_a_sandbox_is_its_disk_alone(
    monkeypatch: pytest.MonkeyPatch, provider: ModalSandboxProvider
) -> None:
    fake = _FakeModal()
    _use(monkeypatch, fake)
    sandbox = await provider.open(SandboxSpec(backend="modal"), sandbox_id="t1")
    assert isinstance(sandbox, ModalSandbox) and await sandbox.endpoint() is None
    args, kw = fake.created
    assert args == () and kw["readiness_probe"] is None
    assert kw["outbound_policy"] == ["block the rest"]
    assert kw["runtime"] == "gvisor" and kw["gpu"] is None and kw["secrets"] == []
    assert kw["region"] is None  # anywhere, unless the spec says
    assert kw["workdir"] == DISK_PATH and kw["env"] is None and kw["volumes"] == {}
    assert fake.tokens == []
    await sandbox.exec(["ls"], timeout=5)
    assert fake.execs[0][1]["workdir"] == DISK_PATH


async def test_a_disk_reaches_only_the_named_hosts_and_its_mounts_take_the_keys(
    monkeypatch: pytest.MonkeyPatch, provider: ModalSandboxProvider
) -> None:
    fake = _FakeModal()
    _use(monkeypatch, fake)
    mounts = (Mount(Location("b", "up/o1/"), "up/o1"),)
    spec = SandboxSpec(backend="modal", hosts=("store.example",), mounts=mounts)
    await provider.open(spec, sandbox_id="t1")
    _, kw = fake.created
    assert kw["outbound_policy"] == [("tls", ["store.example"]), "block the rest"]
    bucket = {"bucket_endpoint_url": "https://r2.example", "secret": "secret:r2"}
    options = {"key_prefix": "up/o1/", "read_only": True, **bucket}
    assert kw["volumes"] == {f"{DISK_PATH}/up/o1": ("mount", "b", options)}
    assert kw["secrets"] == [] and kw["env"] is None


async def test_a_virtual_machine_is_asked_for_by_the_spec_and_takes_no_gpu(
    monkeypatch: pytest.MonkeyPatch, provider: ModalSandboxProvider
) -> None:
    fake = _FakeModal()
    _use(monkeypatch, fake)
    await provider.open(SandboxSpec(backend="modal", vm=True), sandbox_id="t1")
    assert fake.created[1]["runtime"] == "vm"
    with pytest.raises(ValueError, match="takes no GPU"):
        SandboxSpec(backend="modal", vm=True, gpu="L4")


@pytest.mark.parametrize("paths", [("a", "a/b"), ("a/b", "a"), ("a", "a")])
def test_a_mount_never_lands_in_another(paths: tuple[str, ...]) -> None:
    mounts = tuple(Mount(Location("b", "p/"), path) for path in paths)
    with pytest.raises(ValueError, match="overlaps"):
        SandboxSpec(backend="modal", mounts=mounts)


async def test_a_cancelled_command_is_killed_in_the_container(
    monkeypatch: pytest.MonkeyPatch, provider: ModalSandboxProvider
) -> None:
    fake = _FakeModal()
    _use(monkeypatch, fake)
    sandbox = await provider.open(SandboxSpec(backend="modal"), sandbox_id="t1")
    ordinary, running = fake.sandbox.exec.aio, asyncio.Event()

    async def exec_(*argv: str, **kwargs: Any) -> Any:
        process = await ordinary(*argv, **kwargs)
        if argv[0] == "timeout":
            process.wait = _Aio(asyncio.Event().wait)
            running.set()
        return process

    fake.sandbox.exec = _Aio(exec_)
    call = asyncio.ensure_future(sandbox.exec(["sleep", "99"], timeout=100))
    await running.wait()
    call.cancel()
    with pytest.raises(asyncio.CancelledError):
        await call
    (_, kwargs), (kill, _) = fake.execs
    assert kill[:2] == ("sh", "-c") and kill[-1] == kwargs["env"]["ACTANT_COMMAND"]


async def test_services_are_served_behind_a_connect_token(
    monkeypatch: pytest.MonkeyPatch, provider: ModalSandboxProvider
) -> None:
    fake = _FakeModal()
    _use(monkeypatch, fake)
    spec = SandboxSpec(
        backend="modal",
        services={"notes": "pkg.tools:Notes"},
        service_port=9000,
        gpu="L4",
        region=("us-east", "us-west"),
        network=True,
        secrets=("service",),
        scrub_env=("SERVICE_KEY", "OTHER_KEY"),
        env={"MODE": "test"},
    )
    sandbox = await provider.open(spec, sandbox_id="t1")
    assert isinstance(sandbox, ModalSandbox)
    args, kw = fake.created
    assert list(args[:3]) == ["python", "-m", "actant.infra.sandbox.entry"] and len(args) == 4
    assert HostConfig.model_validate_json(args[3]) == HostConfig(
        services={"notes": "pkg.tools:Notes"},
        port=9000,
        bind="0.0.0.0",
        scrub=["SERVICE_KEY", "OTHER_KEY"],
    )
    assert kw["readiness_probe"] == _Probe(tcp=9000)
    assert "encrypted_ports" not in kw and "unencrypted_ports" not in kw
    assert kw["gpu"] == "L4" and kw["outbound_policy"] is None
    assert kw["region"] == ["us-east", "us-west"]
    assert kw["secrets"] == ["secret:service"]
    assert kw["env"] == {"MODE": "test"} and kw["tags"] == {"actant_thread": "t1"}
    assert kw["volumes"] == {} and kw["workdir"] == DISK_PATH
    # The token is minted on first use, then cached until a refresh.
    assert fake.tokens == []
    tok1 = Endpoint("https://sb.modal.host", {Header.AUTHORIZATION: "Bearer tok1"})
    assert await sandbox.endpoint() == tok1 and await sandbox.endpoint() == tok1
    assert fake.tokens == [9000]

    # Agent commands lose the scrubbed keys (argv, no shell) unless passed explicitly.
    await sandbox.exec(["python", "run.py"], timeout=5)
    await sandbox.exec(["python", "run.py"], timeout=5, env={"SERVICE_KEY": "mine"})
    assert [argv for argv, _ in fake.execs] == [
        ("timeout", "5", "env", "-uSERVICE_KEY", "-uOTHER_KEY", "python", "run.py"),
        ("timeout", "5", "env", "-uOTHER_KEY", "python", "run.py"),
    ]

    # attach returns the live handle (one poll, no new token); refresh re-mints.
    assert await provider.attach(spec, "sb-1") is sandbox and fake.tokens == [9000]
    tok2 = Endpoint("https://sb.modal.host", {Header.AUTHORIZATION: "Bearer tok2"})
    assert await sandbox.endpoint(refresh=True) == tok2 and await sandbox.endpoint() == tok2

    # close asks the host to close its instances, with a new token when the old is refused,
    # and terminates whether or not it answers.
    posts: list[tuple[str, str]] = []

    def post(endpoint: Endpoint, path: str, body: bytes, timeout: float) -> tuple[int, bytes]:
        posts.append((endpoint.headers[Header.AUTHORIZATION], path))
        return (401, b"") if len(posts) == 1 else (200, b"{}")

    monkeypatch.setattr(host, "post", post)
    await sandbox.close()
    assert [p for _, p in posts] == [Route.SHUTDOWN] * 2 and posts[1][0] == "Bearer tok3"
    assert fake.terminated
    fake.terminated = False
    monkeypatch.setattr(host, "post", lambda *_: (_ for _ in ()).throw(OSError("gone")))
    await sandbox.close()
    assert fake.terminated
    fake.sandbox.poll = _Aio(_async(0))
    with pytest.raises(KeyError):
        await provider.attach(spec, "sb-1")


async def test_open_fails_with_the_entrypoint_stderr_when_never_ready(
    monkeypatch: pytest.MonkeyPatch, provider: ModalSandboxProvider
) -> None:
    fake = _FakeModal(ready_error=TimeoutError("probe"), exit_code=1)
    _use(monkeypatch, fake)
    spec = SandboxSpec(backend="modal", services={"t": "pkg:T"})
    with pytest.raises(RuntimeError, match="no module pkg"):
        await provider.open(spec, sandbox_id="t1")
    assert fake.terminated


async def test_open_cancelled_before_ready_terminates_the_sandbox(
    monkeypatch: pytest.MonkeyPatch, provider: ModalSandboxProvider
) -> None:
    fake = _FakeModal()

    async def never_ready(timeout: int) -> None:
        del timeout
        await asyncio.Event().wait()

    fake.sandbox.wait_until_ready = _Aio(never_ready)
    _use(monkeypatch, fake)
    spec = SandboxSpec(backend="modal", services={"t": "pkg:T"})
    opening = asyncio.ensure_future(provider.open(spec, sandbox_id="t1"))
    while not fake.created[1]:
        await asyncio.sleep(0)
    await asyncio.sleep(0)
    opening.cancel()
    with pytest.raises(asyncio.CancelledError):
        await opening
    assert fake.terminated


async def test_attach_to_an_exited_sandbox_is_gone(
    monkeypatch: pytest.MonkeyPatch, provider: ModalSandboxProvider
) -> None:
    _use(monkeypatch, _FakeModal(exit_code=0))
    with pytest.raises(KeyError):
        await provider.attach(SandboxSpec(backend="modal"), "sb-1")


async def test_inline_bucket_env(monkeypatch: pytest.MonkeyPatch) -> None:
    fake = _FakeModal()
    _use(monkeypatch, fake)
    keys = {"AWS_ACCESS_KEY_ID": "k", "AWS_SECRET_ACCESS_KEY": "s"}
    provider = ModalSandboxProvider(app_name="app", bucket_env=keys)
    mounts = (Mount(Location("b", "up/"), "up"),)
    await provider.open(SandboxSpec(backend="modal", mounts=mounts), sandbox_id="t")
    assert fake.created[1]["secrets"] == []
    secret = fake.created[1]["volumes"][f"{DISK_PATH}/up"][2]["secret"]
    assert secret == ("dict", {"AWS_REGION": "us-east-1", **keys})


@pytest.mark.parametrize("budget", [0, float("inf")])
def test_the_wait_for_services_is_bounded(budget: float) -> None:
    with pytest.raises(ValueError, match="ready_timeout_s"):
        SandboxSpec(ready_timeout_s=budget)


async def test_a_stop_that_fails_raises(
    monkeypatch: pytest.MonkeyPatch, provider: ModalSandboxProvider
) -> None:
    fake = _FakeModal()
    _use(monkeypatch, fake)
    sandbox = await provider.open(SandboxSpec(backend="modal"), sandbox_id="t1")

    async def broken(*_: Any, **__: Any) -> Any:
        raise RuntimeError("modal is down")

    fake.sandbox.terminate = _Aio(broken)
    with pytest.raises(RuntimeError, match="modal is down"):  # it may still be running
        await asyncio.wait_for(sandbox.close(), 5)


async def test_only_a_missing_sandbox_is_gone(
    monkeypatch: pytest.MonkeyPatch, provider: ModalSandboxProvider
) -> None:
    """A lookup that failed any other way must not open a second sandbox beside the first."""
    fake = _FakeModal()
    _use(monkeypatch, fake)
    for error, seen in (
        (fake.exception.NotFoundError, KeyError),
        (ConnectionError, ConnectionError),
    ):

        async def from_id(*_: Any, error: type[Exception] = error, **__: Any) -> Any:
            raise error("sb-1")

        fake.Sandbox.from_id = _Aio(from_id)
        with pytest.raises(seen):
            await provider.attach(SandboxSpec(backend="modal"), "sb-1")
