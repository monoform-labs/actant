"""A group shares staged rows while keeping each writer on its own identity."""

from dataclasses import replace

import pytest

from actant.runtime.interfaces.receipts import Receipt
from actant.tools.calls import ToolCallRecord


@pytest.mark.parametrize("table", ["thread", "run", "call", "turn", "outside", "receipt"])
async def test_every_group_view_reads_the_same_projections(stores, table):
    left, right, outside = ("a", "parent"), ("b", "child"), ("c", "other")
    await stores.messages.append_user(*outside, "outside")
    async with stores.thread_transactions([right, left, right]) as group:
        writer, reader = group[right], group[left]
        thread = await writer.threads.get(*right)
        await writer.threads.update(replace(thread, parent_thread_id=left[1]))
        await writer.runs.create(*right, run_id="run", max_turns=1)
        await writer.tool_calls.save(
            ToolCallRecord("call", "g", "run", *right, "turn", 1, "work", {})
        )
        await writer.messages.append_user(*right, "staged", turn_id="turn")
        await writer.receipts.put(Receipt("delivery", "id", {"amount": 1}))
        if table == "thread":
            assert [t.id for t in await reader.threads.list_children(left[1])] == [right[1]]
            assert (await reader.threads.get(*right)).parent_thread_id == left[1]
        if table == "run":
            assert await reader.runs.latest_id(*right) == "run"
            assert (await reader.runs.get("run")).agent_id == "b"
        if table == "call":
            assert [c.id for c in await reader.tool_calls.get_by_run("run")] == ["call"]
        if table == "turn":
            assert [m.content for m in await reader.messages.list_for_turn(*right, "turn")] == [
                "staged"
            ]
        if table == "outside":
            assert [m.content for m in await reader.messages.list_for_thread(*outside)] == [
                "outside"
            ]
        if table == "receipt":
            assert await reader.receipts.get("delivery", "id") is None
            assert await writer.receipts.get("delivery", "id") is not None
    assert [m.content for m in await stores.messages.list_for_thread(*right)] == ["staged"]


async def test_an_interrupted_group_releases_its_new_ids_and_discards_all_views(stores):
    import asyncio

    a, b = ("a", "one"), ("b", "two")
    record = ToolCallRecord("call", "g", "run", *a, "turn", 1, "work", {})
    group = None
    with pytest.raises(asyncio.CancelledError):
        async with stores.thread_transactions([b, a]) as group:
            await group[a].runs.create(*a, run_id="run", max_turns=1)
            await group[a].tool_calls.save(record)
            await group[b].messages.append_user(*b, "staged")
            await group[b].receipts.put(Receipt("test", "marker", {}))
            raise asyncio.CancelledError
    assert group is not None
    with pytest.raises(RuntimeError):
        await group[a].threads.get(*a)
    async with stores.thread_transactions([a, b]) as clean:
        assert not await clean[a].messages.list_for_thread(*b)
        assert not await clean[b].receipts.get("test", "marker")
        await clean[b].runs.create(*b, run_id="run", max_turns=1)
        await clean[b].tool_calls.save(replace(record, agent_id=b[0], thread_id=b[1]))
        assert (await clean[a].tool_calls.get("call")).agent_id == b[0]
