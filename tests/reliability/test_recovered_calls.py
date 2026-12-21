"""Recover one previous assistant group only when every record matches its source."""

from dataclasses import replace

import pytest
from temporalio.exceptions import ApplicationError
from test_workflow_thread import _tool_call
from worker_fixtures import context

from actant.llm.messages import Message
from actant.llm.providers.fake import FakeLLM
from actant.runtime.temporal.activities.runs import RunActivities
from actant.runtime.temporal.types import RunTurnInput, StartRunInput
from actant.tools.calls import ToolCallRecord


@pytest.mark.parametrize(
    "change",
    [
        "name",
        "arguments",
        "nested",
        "boolean",
        "agent",
        "thread",
        "index",
        "group",
        "blank",
        "duplicate",
        "extra",
        "absent",
        "prose",
        "exact",
    ],
)
async def test_recover_only_the_complete_matching_call_set(stores, change):
    model = FakeLLM([])
    runs = RunActivities(context(stores, model))
    await runs.start_run(StartRunInput("a", "t", "r", 3))
    await stores.threads.update(replace(await stores.threads.get("a", "t"), turn_count=1))
    first = replace(_tool_call("place", '{"send":true,"options":{"a":1,"b":"v"}}'), id="z")
    second = replace(_tool_call("later"), id="x")
    record = ToolCallRecord(
        "z", "g", "r", "a", "t", "turn", 1, "place", {"options": {"b": "v", "a": 1}, "send": True}
    )
    other = replace(record, id="x", name="later", args={})
    mods = {
        "name": {"name": "other"},
        "arguments": {"args": {}},
        "nested": {"args": {"send": True, "options": {"a": 1, "b": "changed"}}},
        "boolean": {"args": {**record.args, "send": 1}},
        "agent": {"agent_id": "other"},
        "thread": {"thread_id": "elsewhere"},
        "index": {"turn_index": 2},
        "group": {"group_id": "separate"},
        "blank": {"group_id": ""},
    }
    if change != "absent":
        await stores.tool_calls.save(replace(record, **mods.get(change, {})))
    await stores.tool_calls.save(other)
    if change == "extra":
        await stores.tool_calls.save(replace(other, id="unexpected"))
    calls = [first, second] if change != "prose" else []
    if change == "duplicate":
        calls.append(second)
    await stores.messages.append_assistant(
        "a", "t", "turn", Message(role="assistant", content="answer", tool_calls=calls)
    )
    payload = RunTurnInput("a", "t", "r", "turn", 1)
    if change == "exact":
        result = await runs.run_turn(payload)
        assert [call.id for call in result.tool_calls] == ["z", "x"]
        assert result == await runs.run_turn(payload)
    else:
        with pytest.raises(ApplicationError, match="call"):
            await runs.run_turn(payload)
        async with stores.thread_transaction("a", "t") as tx:
            assert not await tx.receipts.get("budget", "r")
            saved = await tx.receipts.get("turn", "turn")
            assert not saved or saved.state == "preparing"
    assert not model.calls
