from dataclasses import replace
from typing import get_type_hints

import pytest
from temporalio.converter import DataConverter

from actant.runtime.temporal.activities.tools import ToolActivities
from actant.runtime.temporal.types import ToolGroupInput
from actant.tools.calls import ToolCallRecord, ToolCallStatus
from worker_fixtures import context


@pytest.mark.parametrize("legacy", [True, False])
async def test_group_collision_never_claims_a_pending_result(stores, legacy):
    tools = ToolActivities(context(stores))
    group = "group_abcdef"
    for name in ("one", "two"):
        await stores.threads.get_or_create("a", name)
        await stores.tool_calls.save(
            ToolCallRecord(
                name,
                group,
                "run-" + name,
                "a",
                name,
                "turn",
                1,
                "act",
                {},
                status=ToolCallStatus.RUNNING,
            )
        )
    await stores.tool_calls.update_status(
        "one", ToolCallStatus.COMPLETED, result={"result": "done"}
    )
    claim = ToolGroupInput("a", "one", "run-one", "turn", group, ["one"])
    converter = DataConverter.default
    raw = await converter.encode([group if legacy else claim])
    [decoded] = await converter.decode(
        raw, [get_type_hints(ToolActivities.finalize_tool_group)["group_id"]]
    )
    await tools.finalize_tool_group(decoded)
    assert not await stores.messages.list_for_thread("a", "two")
    assert len(await stores.messages.list_for_thread("a", "one")) == 1
    with pytest.raises(ValueError):
        await tools.finalize_tool_group(replace(claim, call_ids=["two"]))
    await stores.tool_calls.update_status(
        "two", ToolCallStatus.COMPLETED, result={"result": "second"}
    )
    await tools.finalize_tool_group(decoded)
    if legacy:
        [saved] = await stores.messages.list_for_thread("a", "two")
        assert "second" in str(saved.content)
    else:
        assert not await stores.messages.list_for_thread("a", "two")
