"""A lease can disappear or be replaced without changing the name or backend ID."""

from dataclasses import replace

import pytest

from test_workspace_tool import workspace_call
from actant.runtime.temporal.types import (
    AdmitInput,
    DeferredToolResolution,
    ExecuteInput,
    ResolveToolInput,
)


async def invoke(acts, approval):
    if approval:
        return await acts.tools.resolve_tool(
            ResolveToolInput(
                "a", "t", "run", "call", DeferredToolResolution("call", approved=True)
            )
        )
    return await acts.tools.execute_tool(ExecuteInput("a", "t", "run", "call"))


@pytest.mark.parametrize("approval", [False, True])
@pytest.mark.parametrize("external", [False, True])
@pytest.mark.parametrize("change", ["close", "replace", "id", "none"])
async def test_workspace_is_still_held_after_setup(
    stores, monkeypatch, approval, external, change
):
    ctx, _, acts, _, called = await workspace_call(stores, approval, external=external)
    admitted = await acts.tools.admit_tool(AdmitInput("a", "t", "run", "call"))
    assert admitted.decision == ("await_human" if approval else "execute")
    key = "shared" if external else "t"
    original = acts.tools._call_context

    async def changed(*args, **kwargs):
        result = await original(*args, **kwargs)
        record = await stores.sandboxes.get(key)
        assert record
        if change == "close":
            assert await stores.sandboxes.forget_if(record)
        if change == "replace":
            assert await stores.sandboxes.exchange(record, replace(record, lease_id="next"))
        if change == "id":
            assert result and result.sandbox is not None
            result.sandbox.id = "other"
        return result

    monkeypatch.setattr(acts.tools, "_call_context", changed)
    outcome = await invoke(acts, approval)
    assert outcome.status == ("completed" if change == "none" else "failed")
    assert called == (["box"] if change == "none" else [])
    current = await stores.sandboxes.get(key)
    if change == "replace":
        assert current and current.lease_id == "next"
    if change == "close":
        assert current is None


@pytest.mark.parametrize("approval", [False, True])
@pytest.mark.parametrize("external", [False, True])
@pytest.mark.parametrize("change", ["close", "replace", "handle", "reclaimed", "none"])
async def test_an_admission_is_specific_to_its_lease(stores, approval, external, change):
    from types import SimpleNamespace
    from unittest.mock import AsyncMock, create_autospec
    from actant.infra.sandbox.base import SandboxProvider
    from actant.infra.sandbox.registry import SandboxRegistry

    ctx, _, acts, _, called = await workspace_call(stores, approval, external=external)
    admitted = await acts.tools.admit_tool(AdmitInput("a", "t", "run", "call"))
    assert admitted.decision == ("await_human" if approval else "execute")
    key = "shared" if external else "t"
    record = await stores.sandboxes.get(key)
    assert record
    if change == "close":
        assert await stores.sandboxes.forget_if(record)
    if change in ("replace", "handle"):
        provider_id = "box" if change == "replace" else "different"
        assert await stores.sandboxes.exchange(
            record, replace(record, provider_id=provider_id, lease_id="next")
        )
    provider = create_autospec(SandboxProvider, instance=True)
    provider.open.return_value = provider.attach.return_value = SimpleNamespace(
        id="different" if change == "handle" else "box", close=AsyncMock()
    )
    if change == "reclaimed":
        provider.attach.side_effect = KeyError("gone")
    ctx.sandboxes = SandboxRegistry({"test": provider}, stores.sandboxes)
    result = await invoke(acts, approval)
    assert result.status == ("completed" if change == "none" else "failed")
    assert called == (["box"] if change == "none" else [])
    provider.open.assert_not_awaited()
    assert provider.attach.await_count == int(change in ("none", "reclaimed"))
    if change == "close":
        assert await stores.sandboxes.get(key) is None
