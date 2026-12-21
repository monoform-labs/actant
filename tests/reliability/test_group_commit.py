"""Only the owning execution can publish an entire parallel group."""

from dataclasses import replace

import pytest
from temporalio.testing import ActivityEnvironment
from worker_fixtures import context

from actant.runtime.temporal.activities import TemporalRuntimeActivities
from actant.runtime.temporal.types import StartRunInput, ToolGroupInput
from actant.tools.calls import ToolCallRecord, ToolCallStatus

GROUP = ToolGroupInput("a", "t", "r", "turn", "group", ["one", "two"])


async def ready(stores):
    acts = TemporalRuntimeActivities(context(stores))
    owner = ActivityEnvironment()
    await owner.run(acts.runs.start_run, StartRunInput("a", "t", "r", 3))
    for key in ["two", "one"]:
        await stores.tool_calls.save(
            ToolCallRecord(
                key, "group", "r", "a", "t", "turn", 1, "tool", {}, ToolCallStatus.RUNNING
            )
        )
        assert await stores.tool_calls.update_status(
            key, ToolCallStatus.COMPLETED, result={"result": key}
        )
    return acts.tools, owner


@pytest.mark.parametrize("legacy", [True, False])
async def test_a_group_write_rolls_back_before_retry(stores, monkeypatch, legacy):
    tools, worker = await ready(stores)
    group = "group" if legacy else GROUP
    append = type(stores.messages).append_tool_result

    async def fail(self, *args, **kwargs):
        if args[3] == "two":
            raise OSError("failed after one result")
        return await append(self, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(type(stores.messages), "append_tool_result", fail)
        with pytest.raises(OSError):
            await worker.run(tools.finalize_tool_group, group)
    assert not await stores.messages.list_for_thread("a", "t")
    await worker.run(tools.finalize_tool_group, group)
    await worker.run(tools.finalize_tool_group, group)
    assert [m.tool_call_id for m in await stores.messages.list_for_thread("a", "t")] == [
        "one",
        "two",
    ]


@pytest.mark.parametrize("legacy", [True, False])
@pytest.mark.parametrize("field", ["workflow_run_id", "task_queue", "namespace", "workflow_id"])
async def test_wrong_worker_cannot_append_saved_results(stores, legacy, field):
    tools, owner = await ready(stores)
    other = ActivityEnvironment()
    other.info = replace(owner.info, **{field: "wrong"})
    group = "group" if legacy else GROUP
    await other.run(tools.finalize_tool_group, group)
    assert not await stores.messages.list_for_thread("a", "t")
    await owner.run(tools.finalize_tool_group, group)
    assert len(await stores.messages.list_for_thread("a", "t")) == 2
