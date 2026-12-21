"""The host can select an allocation before the first tool is admitted."""

from dataclasses import replace

import pytest
from test_sandbox_authority import running
from test_workspace_tool import workspace_call

from actant.infra.sandbox.registry import SandboxBinding
from actant.runtime.temporal.activities import TemporalRuntimeActivities
from actant.runtime.temporal.activities.context import ActivityContext
from actant.runtime.temporal.types import AdmitInput, ExecuteInput


@pytest.mark.parametrize("change", ["replaced", "missing", "other", "managed", "conflict", "none"])
async def test_host_selects_the_initial_lease_and_limits_retries(stores, change):
    ctx, agent, thread, provider, live = await running(stores, change != "managed")
    assert ctx.sandboxes and agent.sandbox
    key = "other" if change in ("other", "managed") else "shared"
    if key == "other":
        await ctx.sandboxes.open(key, agent.sandbox)
    row = await stores.sandboxes.get(key)
    assert row
    binding = SandboxBinding.of(row)
    worker = ActivityContext(stores=stores, sandboxes=ctx.sandboxes, application_workspace=binding)
    previous = None
    if change == "replaced":
        assert await stores.sandboxes.exchange(row, replace(row, lease_id="next"))
    if change == "missing":
        assert await stores.sandboxes.forget_if(row)
    if change == "conflict":
        successor = replace(row, lease_id="next")
        assert await stores.sandboxes.exchange(row, successor)
        previous = SandboxBinding.of(successor).key
    provider.reset_mock()
    if change == "none":
        assert await worker.sandbox_for(agent, thread) is live
        resumed = await worker.borrow_sandbox(agent, thread, workspace=binding.key)
        assert resumed.binding == binding and resumed.handle is live
    else:
        with pytest.raises(RuntimeError):
            await worker.borrow_sandbox(agent, thread, workspace=previous)
        provider.open.assert_not_awaited()
        provider.attach.assert_not_awaited()


@pytest.mark.parametrize("replace_first", [True, False])
async def test_first_tool_cannot_borrow_a_successor_even_with_the_same_provider_id(
    stores, replace_first
):
    ctx, _, _, _, called = await workspace_call(stores, False, external=True)
    row = await stores.sandboxes.get("shared")
    assert row
    worker = ActivityContext(
        stores=stores,
        sandboxes=ctx.sandboxes,
        resolve_agent=ctx.resolve_agent,
        application_workspace=SandboxBinding.of(row),
    )
    tools = TemporalRuntimeActivities(worker).tools
    if replace_first:
        assert await stores.sandboxes.exchange(row, replace(row, lease_id="next"))
    admission = await tools.admit_tool(AdmitInput("a", "t", "run", "call"))
    if admission.decision == "execute":
        await tools.execute_tool(ExecuteInput("a", "t", "run", "call"))
    assert called == ([] if replace_first else ["box"])
