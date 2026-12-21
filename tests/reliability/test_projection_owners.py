"""A scoped writer cannot mutate a different thread through a secondary identifier."""

from dataclasses import replace

import pytest

from actant.llm.messages import Message
from actant.runtime.types import RunStatus
from actant.tools.calls import ToolCallRecord, ToolCallStatus


@pytest.mark.parametrize(
    "operation",
    [
        "thread",
        "run",
        "finish",
        "message",
        "new-run",
        "new-call",
        "tool",
        "answer",
        "assistant",
    ],
)
async def test_every_thread_writer_rechecks_the_record_owner(stores, operation):
    owner = ("a", "same")
    other = ("b", "same")
    run = await stores.runs.create(*other, run_id="run", max_turns=4)
    row = await stores.threads.get_or_create(*other)
    call = ToolCallRecord(
        "call", "g", run.id, *other, "turn", 1, "task", {}, status=ToolCallStatus.WAITING
    )
    await stores.tool_calls.save(call)
    with pytest.raises(ValueError, match="thread"):
        async with stores.thread_transaction(*owner) as tx:
            await tx.messages.append_user(*owner, "abort this")
            if operation == "thread":
                await tx.threads.update(replace(row, turn_count=91))
            elif operation == "run":
                await tx.runs.update(replace(run, turn_count=88))
            elif operation == "finish":
                await tx.runs.finish(run.id, RunStatus.IDLE)
            elif operation == "message":
                await tx.messages.append_user(*other, "wrong")
            elif operation == "new-run":
                await tx.runs.create(*other, run_id="wrong", max_turns=4)
            elif operation == "new-call":
                await tx.tool_calls.save(replace(call, id="wrong"))
            elif operation == "tool":
                await tx.tool_calls.update_status(call.id, ToolCallStatus.FAILED)
            elif operation == "answer":
                await tx.tool_calls.finish_waiting(
                    call.id, ToolCallStatus.COMPLETED, result="wrong"
                )
            else:
                await tx.messages.append_assistant_with_tool_calls(
                    *owner,
                    "turn",
                    Message(role="assistant", content="bad"),
                    [replace(call, id="wrong")],
                )
    assert not await stores.messages.list_for_thread(*owner)
    assert not await stores.messages.list_for_thread(*other)
    assert await stores.runs.list_for_thread(*other) == [run]
    assert await stores.threads.get(*other) == row
    assert await stores.tool_calls.get(call.id) == call
    with pytest.raises(KeyError):
        await stores.tool_calls.get("wrong")


async def test_a_run_id_cannot_be_moved_by_changing_a_copy_of_its_owner(stores):
    run = await stores.runs.create("a", "thread", run_id="r", max_turns=7)
    with pytest.raises(ValueError, match="thread"):
        await stores.runs.update(replace(run, agent_id="b", max_turns=1000))
    assert await stores.runs.get(run.id) == run
