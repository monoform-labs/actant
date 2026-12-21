"""The arguments to a direct writer must stay attached to the lock it waits for."""

import asyncio

import pytest

from actant.llm.messages import Message
from actant.tools.calls import ToolCallRecord

A = ("a", "t")
B = ("b", "t")


async def suspended(stores, operation, change):
    entered = asyncio.Event()

    async def task():
        entered.set()
        return await operation

    async with stores.thread_transaction(*A):
        writer = asyncio.create_task(task())
        await entered.wait()
        assert not writer.done()
        change()
    return await asyncio.wait_for(writer, 3)


@pytest.mark.parametrize("kind", ["thread", "run", "call", "assistant"])
async def test_a_request_cannot_be_redirected_to_an_unlocked_owner(stores, kind):
    thread = await stores.threads.get_or_create(*A)
    other = await stores.threads.get_or_create(*B)
    run = await stores.runs.create(*A, run_id="run", max_turns=1)
    second = await stores.runs.create(*B, run_id="other", max_turns=1)
    call = ToolCallRecord("id", "group", "run", *A, "turn", 1, "work", {})
    thread.turn_count = 3
    run.turn_count = 3

    def change():
        thread.agent_id = run.agent_id = call.agent_id = B[0]
        run.id = second.id
        call.run_id = second.id

    if kind == "thread":
        await suspended(stores, stores.threads.update(thread), change)
        assert (await stores.threads.get(*A)).turn_count == 3
        assert await stores.threads.get(*B) == other
    elif kind == "run":
        await suspended(stores, stores.runs.update(run), change)
        assert (await stores.runs.get("run")).turn_count == 3
        assert await stores.runs.get("other") == second
    else:
        pending = (
            stores.tool_calls.save(call)
            if kind == "call"
            else stores.messages.append_assistant_with_tool_calls(
                *A, "turn", Message(role="assistant", content="accepted"), [call]
            )
        )
        await suspended(stores, pending, change)
        saved = await stores.tool_calls.get("id")
        assert (saved.agent_id, saved.thread_id, saved.run_id) == (*A, "run")


@pytest.mark.parametrize("kind", ["status", "waiting", "tool", "summary", "assistant", "group"])
async def test_mutating_a_nested_payload_cannot_change_an_in_flight_write(stores, kind):
    import json
    from actant.infra.blocks import CompactionBlock
    from actant.tools.calls import ToolCallStatus

    nested = [1]
    data = {"nested": nested}
    call = ToolCallRecord(
        "id", "group", "run", *A, "turn", 1, "work", {}, status=ToolCallStatus.WAITING
    )
    message = Message(
        role="assistant", content="reply", thought_summary="reason", reasoning_items=[data]
    )
    block = CompactionBlock(
        summary="summary",
        kept=["first"],
        reason="why",
        tokens_before=1,
        tokens_after=1,
        images_before=0,
        images_after=0,
    )

    def change():
        nested.append(2)
        block.kept.append("second")
        message.tag = "late"
        message.content = "other"

    if kind in ("status", "waiting"):
        await stores.tool_calls.save(call)
        if kind == "status":
            pending = stores.tool_calls.update_status(
                call.id, ToolCallStatus.WAITING, wait_request={"nested": [nested]}, result=data
            )
        else:
            pending = stores.tool_calls.finish_waiting(
                call.id, ToolCallStatus.COMPLETED, result=data
            )
        assert await suspended(stores, pending, change)
        current = await stores.tool_calls.get(call.id)
        assert current.result == {"nested": [1]}
        if kind == "status":
            assert current.wait_request == {"nested": [[1]]}
    elif kind == "tool":
        await suspended(
            stores, stores.messages.append_tool_result(*A, "turn", "id", "work", data), change
        )
        [tool] = await stores.messages.list_for_thread(*A)
        assert json.loads(tool.content) == {"nested": [1]}
    elif kind == "summary":
        await suspended(stores, stores.messages.append_compaction(*A, block), change)
        [summary] = await stores.messages.list_for_thread(*A)
        assert summary.content[0].kept == ["first"]
    else:
        append = (
            stores.messages.append_assistant(*A, "turn", message)
            if kind == "assistant"
            else stores.messages.append_assistant_with_tool_calls(*A, "turn", message, [call])
        )
        await suspended(stores, append, change)
        [row] = await stores.messages.list_for_thread(*A)
        assert (
            row.tag is None and row.content == "reply" and row.reasoning_items == [{"nested": [1]}]
        )
