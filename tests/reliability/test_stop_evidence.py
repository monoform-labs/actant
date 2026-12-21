"""An inconsistent server description cannot authorize a close or a new pin."""

from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
from temporalio.client import WorkflowExecutionStatus as Status
from temporalio.service import RPCError, RPCStatusCode
from temporalio.testing import ActivityEnvironment
from worker_fixtures import context

from actant.runtime import AgentRuntime, CancellationState
from actant.runtime.temporal.activities.runs import RunActivities
from actant.runtime.temporal.types import FinalizeRunInput, StartRunInput
from actant.runtime.types.threads import ThreadStatus


@pytest.mark.parametrize("phase", ["legacy", "active", "finished"])
@pytest.mark.parametrize(
    "changed",
    [
        "control",
        "run_id",
        "id",
        "namespace",
        "task_queue",
        "workflow_type",
        "status",
        "close_time",
    ],
)
async def test_description_must_identify_the_same_execution_and_state(stores, phase, changed):
    client = Mock(namespace="ns")
    runtime = AgentRuntime(client=client, stores=stores)
    workflow = runtime._workflow_id("a", "t")
    description = SimpleNamespace(
        id=workflow,
        run_id="exec",
        namespace="ns",
        task_queue=runtime.config.task_queue,
        workflow_type="AgentThreadWorkflow",
        status=Status.COMPLETED,
        close_time=1,
    )
    if phase == "legacy":
        description.status = Status.RUNNING
        description.close_time = None
        thread = await stores.threads.get_or_create("a", "t")
        thread.status, thread.active_run_id = ThreadStatus.ACTIVE, "run"
        await stores.threads.update(thread)
    else:
        env = ActivityEnvironment()
        env.info = replace(
            env.info,
            workflow_id=workflow,
            workflow_run_id="exec",
            namespace="ns",
            task_queue=runtime.config.task_queue,
        )
        runs = RunActivities(context(stores))
        await env.run(runs.start_run, StartRunInput("a", "t", "run", 3))
        if phase == "finished":
            await env.run(runs.finalize_run, FinalizeRunInput("a", "t", "run", "completed", 0))
    before = await stores.threads.get("a", "t")
    handle = Mock(run_id="exec", id=workflow)
    client.get_workflow_handle.return_value = handle
    handle.describe = AsyncMock(return_value=description)
    handle.execute_update = AsyncMock(return_value=True)
    if phase == "active":
        handle.execute_update.side_effect = RPCError("gone", RPCStatusCode.NOT_FOUND, b"")
    handle.cancel = AsyncMock()
    handle.query = AsyncMock(
        return_value=SimpleNamespace(
            cancelled=False, agent_id="a", thread_id="t", current_run_id="run"
        )
    )
    if changed != "control":
        value = {
            "status": None,
            "close_time": (1 if phase == "legacy" else None),
            "run_id": ("" if phase == "legacy" else "other"),
        }.get(changed, "other")
        setattr(description, changed, value)
    result = await runtime.cancel_thread("a", "t", operation_id="stop")
    if changed == "control":
        assert result.acknowledged
        assert result.execution_id == "exec"
        assert (await stores.threads.get("a", "t")).status == ThreadStatus.CANCELLED
    else:
        assert result.state == CancellationState.UNRESOLVED and not result.acknowledged
        assert not result.cleanup_complete
        if phase == "legacy":
            assert result.execution_id is None
        if phase != "active":
            handle.execute_update.assert_not_awaited()
        handle.cancel.assert_not_awaited()
        assert await stores.threads.get("a", "t") == before


@pytest.mark.parametrize(
    "changed", ["agent_id", "thread_id", "current_run_id", "cancelled", "control"]
)
async def test_legacy_address_is_only_a_candidate(stores, changed):
    from runtime_fixtures import legacy_handle

    thread = await stores.threads.get_or_create("a-b", "t")
    thread.active_run_id, thread.status = "opaque", ThreadStatus.ACTIVE
    await stores.threads.update(thread)
    handle = legacy_handle("a-b", "t", "opaque", "exec")
    if changed != "control":
        state = handle.query.return_value
        handle.query.return_value = replace(
            state, **{changed: True if changed == "cancelled" else "other"}
        )
    client = Mock()
    client.get_workflow_handle.return_value = handle
    runtime = AgentRuntime(client=client, stores=stores)
    result = await runtime.cancel_thread("a-b", "t", operation_id="stop")
    if changed == "control":
        assert result.acknowledged and result.execution_id == "exec"
        handle.cancel.assert_awaited_once()
        return
    assert result.state == CancellationState.UNRESOLVED and result.execution_id is None
    handle.execute_update.assert_not_awaited()
    handle.cancel.assert_not_awaited()
    assert await stores.threads.get("a-b", "t") == thread
