"""Delay the provider itself and the store operation on either side of publication."""

import asyncio
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import AsyncMock, create_autospec

import pytest
from test_workflow_thread import _EchoTool, _tool_call
from worker_fixtures import context, wait

from actant.infra.sandbox.base import SandboxProvider, SandboxSpec
from actant.infra.sandbox.registry import SandboxRegistry
from actant.llm.providers.fake import FakeLLM, FakeResponse
from actant.runtime import resources
from actant.runtime.temporal.activities import TemporalRuntimeActivities
from actant.runtime.temporal.types import (
    AdmitInput,
    ApplyThreadCancellationInput,
    FinalizeRunInput,
    RunTurnInput,
    StartRunInput,
)


@pytest.mark.parametrize("pause", ["provider", "publish", "ack"])
async def test_cancelled_tool_cannot_keep_a_resource_at_any_open_boundary(
    stores, pause, monkeypatch
):
    blocked, proceed = asyncio.Event(), asyncio.Event()
    provider = create_autospec(SandboxProvider, instance=True)
    live = SimpleNamespace(id="backend-id", close=AsyncMock())
    registry = SandboxRegistry({"test": provider}, stores.sandboxes)
    exchange = stores.sandboxes.exchange

    async def hold():
        blocked.set()
        await wait(proceed)

    async def delayed(previous, candidate):
        if candidate.transition is None and pause == "publish":
            await hold()
        won = await exchange(previous, candidate)
        if candidate.transition is None and pause == "ack":
            await hold()
        return won

    async def open_handle(*args, **kwargs):
        if pause == "provider":
            await hold()
        return live

    provider.open.side_effect = open_handle
    provider.attach.return_value = live
    monkeypatch.setattr(stores.sandboxes, "exchange", delayed)
    call = _tool_call("echo")

    class Tool(_EchoTool):
        needs_sandbox = True

    tool = Tool()
    built = AsyncMock(wraps=tool.build)
    monkeypatch.setattr(tool, "build", built)
    ctx = context(
        stores, FakeLLM([FakeResponse(tool_calls=[call])]), tools=[tool], sandboxes=registry
    )
    definition = replace(await ctx.agent("a", "t"), sandbox=SandboxSpec(backend="test"))
    ctx.resolve_agent = AsyncMock(return_value=definition)
    acts = TemporalRuntimeActivities(ctx)
    await acts.runs.start_run(StartRunInput("a", "t", "old", 3))
    await acts.runs.run_turn(RunTurnInput("a", "t", "old", "turn", 1))
    request = asyncio.create_task(acts.tools.admit_tool(AdmitInput("a", "t", "old", call.id)))
    try:
        await wait(blocked)
        await asyncio.wait_for(
            acts.threads.apply_thread_cancellation(ApplyThreadCancellationInput("a", "t", "old")),
            3,
        )
    finally:
        proceed.set()
        await request
    assert await stores.sandboxes.get("t") is None
    assert "t" not in registry._live
    built.assert_not_awaited()
    live.close.assert_awaited_once()
    assert provider.open.await_count == 1


async def test_transfer_preserves_workspace_and_old_release_cannot_touch_it(stores):
    provider = create_autospec(SandboxProvider, instance=True)
    live = SimpleNamespace(id="reused", close=AsyncMock())
    provider.open.return_value = provider.attach.return_value = live
    registry = SandboxRegistry({"test": provider}, stores.sandboxes)
    ctx = context(stores, sandboxes=registry)
    agent = replace(await ctx.agent("a", "t"), sandbox=SandboxSpec(backend="test"))
    runs = TemporalRuntimeActivities(ctx).runs
    await runs.start_run(StartRunInput("a", "t", "one", 3))
    thread = await stores.threads.get("a", "t")
    assert await ctx.sandbox_for(agent, thread) is live
    first = await stores.sandboxes.get("t")
    assert first
    await runs.finalize_run(FinalizeRunInput("a", "t", "one", "completed", 0))
    await runs.start_run(StartRunInput("a", "t", "two", 3))
    assert await ctx.sandbox_for(agent, await stores.threads.get("a", "t")) is live
    second = await stores.sandboxes.get("t")
    assert second and second.lease_id != first.lease_id and second.owner_id != first.owner_id
    assert await resources.release(stores, registry, "t", resources.Owner("a", "t", "one", 1))
    assert await stores.sandboxes.get("t") == second
    with pytest.raises(resources.SandboxUnavailable):
        await ctx.sandbox_for(agent, thread)
    assert provider.open.await_count == 1
    live.close.assert_not_awaited()


async def test_retirement_obligation_survives_a_failed_close_and_fresh_local_runtime(stores):
    from actant.runtime.cancellation import record_cancelled
    from actant.runtime.local import LocalThreadRuntime

    provider = create_autospec(SandboxProvider, instance=True)
    live = SimpleNamespace(id="reused", close=AsyncMock(side_effect=[TimeoutError, None]))
    provider.open.return_value = provider.attach.return_value = live

    def fresh():
        return context(stores, sandboxes=SandboxRegistry({"test": provider}, stores.sandboxes))

    ctx = fresh()
    agent = replace(await ctx.agent("a", "t"), sandbox=SandboxSpec(backend="test"))
    await TemporalRuntimeActivities(ctx).runs.start_run(StartRunInput("a", "t", "run", 3))
    await ctx.sandbox_for(agent, await stores.threads.get("a", "t"))
    assert await record_cancelled(stores, "a", "t", expected_run_id="run")
    assert not await LocalThreadRuntime(ctx).retry_release("a", "t", "run")
    jobs = await stores.due_receipts("retirement", "", before=1e12, limit=8)
    assert len(jobs) == 1 and jobs[0].key == "run"
    assert await LocalThreadRuntime(fresh()).retry_release("a", "t", "run")
    assert await stores.sandboxes.get("t") is None
    assert not await stores.due_receipts("retirement", "", before=1e12, limit=8)
    assert live.close.await_count == 2
    assert await LocalThreadRuntime(fresh()).retry_release("a", "t", "run")
    assert live.close.await_count == 2


async def test_worker_retires_a_failed_close_without_repeating_the_stop(stores):
    from actant.runtime import AgentRuntime, CancellationState
    from test_v2_cancel import terminal
    from worker_fixtures import PausedModel, worker

    provider = create_autospec(SandboxProvider, instance=True)
    live = SimpleNamespace(id="id", close=AsyncMock(side_effect=[TimeoutError, None]))
    provider.open.return_value = provider.attach.return_value = live

    class WithSandbox(PausedModel):
        async def complete(self, *args, **kwargs):
            assert await ctx.sandbox_for(agent, await stores.threads.get("a", "t")) is live
            return await super().complete(*args, **kwargs)

    model = WithSandbox()
    ctx = context(stores, model, sandboxes=SandboxRegistry({"test": provider}, stores.sandboxes))
    agent = replace(await ctx.agent("a", "t"), sandbox=SandboxSpec(backend="test"))
    async with worker(ctx) as (runtime, send):
        try:
            first = await send("start")
            await wait(model.entered[0])
            # This test driver does not own the worker's execution.
            with pytest.raises(resources.SandboxUnavailable):
                await ctx.sandbox_for(agent, await stores.threads.get("a", "t"))
            provider.open.assert_awaited_once()
            stop = await runtime.cancel_thread("a", "t", operation_id="stable")
            assert await terminal(first) == "cancelled"
            incomplete = await runtime.cancellation_receipt("a", "t", "stable")
            assert incomplete and incomplete.state == CancellationState.UNRESOLVED
            assert stop.run_id
            async with stores.thread_transaction("a", "t") as tx:
                row = await tx.receipts.get("retirement", stop.run_id)
                assert row and row.state == "pending"
                await tx.receipts.put(replace(row, ready_at=0))
            fresh = AgentRuntime(
                client=runtime.client,
                stores=stores,
                config=runtime.config,
                sandboxes=SandboxRegistry({"test": provider}, stores.sandboxes),
            )
            assert await fresh.reconcile_pending() == 1
            assert await stores.sandboxes.get("t") is None
            result = await fresh.cancel_thread("a", "t", operation_id="stable")
            assert result.state == CancellationState.CONFIRMED
            assert live.close.await_count == 2
        finally:
            model.release_all()
