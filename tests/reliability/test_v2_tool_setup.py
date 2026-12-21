"""An abandoned tool worker should not reopen a resource after its owner closed it."""

from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import AsyncMock, create_autospec

from actant.infra.sandbox.base import SandboxProvider, SandboxSpec
from actant.infra.sandbox.registry import SandboxRegistry
from actant.llm.providers.fake import FakeLLM, FakeResponse
from actant.runtime.temporal.activities import TemporalRuntimeActivities
from actant.runtime.temporal.types import (
    AdmitInput,
    ApplyThreadCancellationInput,
    ExecuteInput,
    RunTurnInput,
    StartRunInput,
)
from worker_fixtures import context
from test_workflow_thread import _EchoTool, _tool_call


async def test_delayed_tool_resolution_cannot_reopen_closed_sandbox(stores):
    first = SimpleNamespace(id="before", close=AsyncMock())
    late = SimpleNamespace(id="late", close=AsyncMock())
    provider = create_autospec(SandboxProvider, instance=True)
    provider.open.side_effect = [first, late]
    registry = SandboxRegistry({"test": provider}, stores.sandboxes)
    call = _tool_call("echo")

    class Echo(_EchoTool):
        needs_sandbox = True

    tool = Echo()
    ctx = context(
        stores, FakeLLM([FakeResponse(tool_calls=[call])]), tools=[tool], sandboxes=registry
    )
    agent = replace(await ctx.agent("a", "t"), sandbox=SandboxSpec(backend="test"))
    acts = TemporalRuntimeActivities(ctx)

    async def resolve(*_):
        return agent

    ctx.resolve_agent = resolve
    await acts.runs.start_run(StartRunInput("a", "t", "r", 4))
    await acts.runs.run_turn(RunTurnInput("a", "t", "r", "turn", 1))
    await acts.tools.admit_tool(AdmitInput("a", "t", "r", call.id))
    assert provider.open.await_count == 1

    async def after_stop(*_):
        kwargs = {"run_id": "r"} if hasattr(ApplyThreadCancellationInput, "run_id") else {}
        await acts.threads.apply_thread_cancellation(
            ApplyThreadCancellationInput("a", "t", **kwargs)
        )
        first.close.assert_awaited_once()
        assert await stores.sandboxes.get("t") is None
        return agent

    ctx.resolve_agent = after_stop
    await acts.tools.execute_tool(ExecuteInput("a", "t", "r", call.id))
    saved = await stores.sandboxes.get("t")
    assert saved is None and provider.open.await_count == 1


async def test_late_close_cannot_delete_successor_resource(stores, monkeypatch):
    """Stop the old owner between its final check and a registry read on another worker."""
    import asyncio

    from worker_fixtures import wait

    live = SimpleNamespace(id="new-sandbox", close=AsyncMock())
    backend = create_autospec(SandboxProvider, instance=True)
    backend.open.return_value = backend.attach.return_value = live
    # Separate registries model two worker processes sharing the durable store.
    old_registry = SandboxRegistry({"test": backend}, stores.sandboxes)
    new_registry = SandboxRegistry({"test": backend}, stores.sandboxes)
    old = TemporalRuntimeActivities(context(stores, sandboxes=old_registry))
    newer = context(stores, sandboxes=new_registry)
    agent = replace(await newer.agent("a", "t"), sandbox=SandboxSpec(backend="test"))
    new = TemporalRuntimeActivities(newer)
    await old.runs.start_run(StartRunInput("a", "t", "old", 4))
    checked, release = asyncio.Event(), asyncio.Event()
    get = stores.sandboxes.get

    async def pause(sandbox_id):
        if not checked.is_set():
            checked.set()
            await wait(release)
        return await get(sandbox_id)

    monkeypatch.setattr(stores.sandboxes, "get", pause)
    kwargs = {"run_id": "old"} if hasattr(ApplyThreadCancellationInput, "run_id") else {}
    cleanup = asyncio.create_task(
        old.threads.apply_thread_cancellation(ApplyThreadCancellationInput("a", "t", **kwargs))
    )
    try:
        await wait(checked)
        await new.runs.start_run(StartRunInput("a", "t", "new", 4))
        thread = await stores.threads.get("a", "t")
        assert thread.active_run_id == "new"
        await newer.sandbox_for(agent, thread)
        assert (await get("t")).provider_id == live.id
    finally:
        release.set()
        await cleanup
    after = await get("t")
    assert after is not None and after.provider_id == live.id
    live.close.assert_not_awaited()
