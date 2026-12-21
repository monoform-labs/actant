"""Only the current open run can start or finish a sandbox lookup."""

from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import AsyncMock, create_autospec

import pytest
from temporalio.testing import ActivityEnvironment
from test_interrupted_effects import start_stop
from worker_fixtures import context

from actant.infra.sandbox import SandboxAccess
from actant.infra.sandbox.base import SandboxProvider, SandboxSpec
from actant.infra.sandbox.registry import SandboxRegistry
from actant.runtime import resources
from actant.runtime.temporal.activities import TemporalRuntimeActivities
from actant.runtime.temporal.types import StartRunInput
from actant.runtime.types.threads import RunStatus


async def running(stores, external=False, spec=None):
    provider = create_autospec(SandboxProvider, instance=True)
    live = SimpleNamespace(id="real", close=AsyncMock())
    provider.open.return_value = provider.attach.return_value = live
    registry = SandboxRegistry({"test": provider}, stores.sandboxes)
    ctx = context(stores, sandboxes=registry)
    spec = spec or SandboxSpec(backend="test")
    agent = replace(await ctx.agent("a", "t"), sandbox=spec)
    if external:
        await registry.open("shared", spec)
        registry._live.clear()
        provider.reset_mock()
    await TemporalRuntimeActivities(ctx).runs.start_run(
        StartRunInput("a", "t", "run", 3, sandbox_id="shared" if external else None)
    )
    return ctx, agent, await stores.threads.get("a", "t"), provider, live


@pytest.mark.parametrize("external", [False, True])
@pytest.mark.parametrize(
    "fault", ["stop", "terminal", "owner", "access", "other", "route", "none"]
)
async def test_no_sandbox_work_before_rechecking_the_exact_active_owner(stores, external, fault):
    ctx, agent, thread, provider, live = await running(stores, external)
    if fault == "stop":
        await start_stop(stores)
    elif fault == "terminal":
        await stores.runs.finish("run", RunStatus.FAILED)
    elif fault == "owner":
        async with stores.thread_transaction("a", "t") as tx:
            row = await tx.receipts.get("owner", "current")
            assert row
            await tx.receipts.put(replace(row, data={**row.data, "run_id": "different"}))
    elif fault == "access":
        await stores.threads.update(
            replace(thread, sandbox_access=SandboxAccess("worker", writable=["mine"]))
        )
    elif fault == "other":
        if external:
            assert ctx.sandboxes and agent.sandbox
            await ctx.sandboxes.open("different", agent.sandbox)
            ctx.sandboxes._live.clear()
            provider.reset_mock()
            thread = replace(thread, sandbox_id="different")
        else:
            await stores.threads.update(replace(thread, sandbox_id="different"))

    async def use():
        return await ctx.sandbox_for(agent, thread, run_id="run")

    if fault == "none":
        assert await use() is live
        assert provider.attach.await_count + provider.open.await_count == 1
        return
    with pytest.raises(resources.SandboxUnavailable):
        if fault == "route":
            env = ActivityEnvironment()
            env.info = replace(
                env.info, workflow_type="AgentThreadWorkflow", activity_type="execute_tool"
            )
            await env.run(use)
        else:
            await use()
    provider.open.assert_not_awaited()
    provider.attach.assert_not_awaited()
    live.close.assert_not_awaited()


@pytest.mark.parametrize("external", [False, True])
@pytest.mark.parametrize("fault", ["stop", "terminal", "access"])
async def test_late_handle_cannot_escape_a_revoked_grant(stores, external, fault):
    ctx, agent, thread, provider, live = await running(stores, external)

    async def revoke(*args, **kwargs):
        if fault == "stop":
            await start_stop(stores)
        elif fault == "terminal":
            await stores.runs.finish("run", RunStatus.FAILED)
        else:
            await stores.threads.update(replace(thread, sandbox_access=SandboxAccess("worker")))
        return live

    (provider.attach if external else provider.open).side_effect = revoke
    with pytest.raises(RuntimeError):
        await ctx.sandbox_for(agent, thread, run_id="run")
    if external:
        live.close.assert_not_awaited()
        assert await stores.sandboxes.get("shared")
    else:
        assert not await stores.sandboxes.get("t")
        live.close.assert_awaited_once()
