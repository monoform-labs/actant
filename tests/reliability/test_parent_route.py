"""A supervised child must be reachable by its parent's control route."""

from dataclasses import replace
from unittest.mock import AsyncMock, Mock

import pytest
from temporalio.testing import ActivityEnvironment
from worker_fixtures import context

from actant.runtime import AgentRuntime
from actant.runtime.temporal.activities.runs import RunActivities
from actant.runtime.temporal.types import StartRunInput, FinalizeRunInput


@pytest.mark.parametrize("finished", [False, True])
@pytest.mark.parametrize("change", ["namespace", "task_queue", "workflow_id_prefix", "control"])
async def test_parent_cannot_admit_a_child_it_cannot_later_stop(
    stores, monkeypatch, change, finished
):
    original = AgentRuntime(client=Mock(namespace="ns"), stores=stores)
    env = ActivityEnvironment()
    env.info = replace(
        env.info,
        workflow_id=original._workflow_id("a", "parent"),
        workflow_run_id="exec",
        task_queue=original.config.task_queue,
        namespace="ns",
    )
    runs = RunActivities(context(stores))
    await env.run(runs.start_run, StartRunInput("a", "parent", "r", 4))
    if finished:
        await env.run(runs.finalize_run, FinalizeRunInput("a", "parent", "r", "completed", 0))
    client = Mock(namespace="other" if change == "namespace" else "ns")
    config = (
        replace(original.config, **{change: "other"})
        if change in ("task_queue", "workflow_id_prefix")
        else original.config
    )
    runtime = AgentRuntime(client=client, stores=stores, config=config)
    dispatch = AsyncMock(side_effect=lambda item: item)
    monkeypatch.setattr(runtime, "dispatch_message", dispatch)

    async def submit():
        return await runtime.submit_message(
            "a", "child", "do", parent_thread_id="parent", parent_agent_id="a", parent_run_id="r"
        )

    if change == "control":
        accepted = await submit()
        dispatch.assert_awaited_once_with(accepted)
        return
    with pytest.raises(ValueError, match="parent"):
        await submit()
    dispatch.assert_not_awaited()
    with pytest.raises(KeyError):
        await stores.threads.get("a", "child")
