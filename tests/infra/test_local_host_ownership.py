"""A local workspace may have only one live service host."""

import asyncio
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, AsyncMock

import pytest
from actant.infra.sandbox import local
from actant.infra.sandbox.base import SandboxSpec, Endpoint

SPEC = SandboxSpec(services={"s": "m:Service"})


@pytest.mark.parametrize("cancel", [True, False])
async def test_one_start_per_directory_without_blocking_other_keys(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, cancel: bool
) -> None:
    started, release = asyncio.Event(), asyncio.Event()
    attempts = []

    async def prepare(spec: SandboxSpec, root: Path):
        attempts.append(root.name)
        if root.name == "one":
            started.set()
            await release.wait()
        return Endpoint("http://example.invalid"), SimpleNamespace(returncode=None)

    monkeypatch.setattr(local, "start_host", prepare)
    provider = local.LocalSandboxProvider(tmp_path)
    first = asyncio.create_task(provider.open(SPEC, sandbox_id="one"))
    await asyncio.wait_for(started.wait(), 2)
    path = str(tmp_path / "one")
    others = [asyncio.create_task(provider.attach(SPEC, path)) for _ in range(7)]
    try:
        await asyncio.wait_for(provider.open(SPEC, sandbox_id="two"), 2)
        if cancel:
            first.cancel()
    finally:
        release.set()
        joined = await asyncio.gather(first, *others, return_exceptions=True)
    if cancel:
        assert isinstance(joined.pop(0), asyncio.CancelledError)
    assert all(isinstance(handle, local.LocalSandbox) and handle is joined[0] for handle in joined)
    assert attempts.count("one") == 1 + int(cancel)
    assert attempts.count("two") == 1


async def test_a_reaped_host_is_never_signalled_again(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    process = AsyncMock()
    process.returncode = 0
    signal = Mock()
    monkeypatch.setattr(local, "_signal_group", signal)
    handle = local.LocalSandbox(tmp_path, host_process=process)
    await handle.close()
    signal.assert_not_called()


def real_spec() -> SandboxSpec:
    return SandboxSpec(
        services={"counter": "service_fixtures:Counter"},
        env={"PYTHONPATH": str(Path(__file__).parent)},
    )


async def test_service_process_excludes_another_launcher_until_exit(tmp_path: Path) -> None:
    first, second = local.LocalSandboxProvider(tmp_path), local.LocalSandboxProvider(tmp_path)
    spec = real_spec()
    active = await first.open(spec, sandbox_id="box")
    extra = None
    try:
        with pytest.raises(RuntimeError, match="already"):
            extra = await second.open(spec, sandbox_id="box")
    finally:
        if extra is not None:
            await extra.close()
        await active.close()
    fresh = await second.open(spec, sandbox_id="box")
    try:
        assert await fresh.endpoint() is not None
    finally:
        await fresh.close()


@pytest.mark.parametrize("active", [True, False])
async def test_a_registry_close_never_restarts_a_host(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, active: bool
) -> None:
    from actant.infra.sandbox.registry import SandboxRegistry
    from actant.infra.sandbox.store import InMemorySandboxStore

    store = InMemorySandboxStore()
    creator = local.LocalSandboxProvider(tmp_path)
    outsider = local.LocalSandboxProvider(tmp_path)
    first = SandboxRegistry({"local": creator}, store)
    second = SandboxRegistry({"local": outsider}, store)
    opened = await first.open_bound("workspace", real_spec())
    if not active:
        await opened.handle.close()
    start = AsyncMock(wraps=local.start_host)
    monkeypatch.setattr(local, "start_host", start)
    try:
        confirmed = await second.close_checked("workspace", binding=opened.binding)
        assert confirmed is (not active)
        start.assert_not_awaited()
        if active:
            assert await first.close_checked("workspace", binding=opened.binding)
        assert await store.get("workspace") is None
    finally:
        await opened.handle.close()


async def test_registry_restart_invalidates_the_original_binding(tmp_path: Path) -> None:
    from actant.infra.sandbox.registry import SandboxRegistry
    from actant.infra.sandbox.store import InMemorySandboxStore

    registry = SandboxRegistry(
        {"local": local.LocalSandboxProvider(tmp_path)}, InMemorySandboxStore()
    )
    first = await registry.open_bound("box", real_spec())
    await first.handle.close()
    with pytest.raises(RuntimeError):
        await registry.resume_bound("box", first.binding.key)
    fresh = await registry.attach_bound("box")
    try:
        assert fresh.binding != first.binding
        assert fresh.handle.id == first.handle.id
        assert not await registry.close_checked("box", binding=first.binding)
        assert await fresh.handle.endpoint() != await first.handle.endpoint()
    finally:
        await fresh.handle.close()
