"""A provider call ID cannot replace another thread's work or a completed result."""

import asyncio
from dataclasses import replace

import pytest

from actant.llm.messages import Message
from actant.llm.providers.fake import FakeLLM, FakeResponse
from actant.runtime.local import LocalThreadRuntime
from actant.runtime.effects import EffectState, interrupt
from actant.runtime.temporal.activities.call_ids import allocate_calls
from actant.runtime.temporal.types import RunTurnInput
from actant.runtime.temporal.types import RunOutcome, ThreadInput
from worker_fixtures import context
from test_workflow_thread import _EchoTool, _tool_call
from actant.tools.calls import ToolCallRecord, ToolCallStatus


def call(name):
    return ToolCallRecord("id", "group", name, "a", name, "turn", 1, "tool", {})


async def test_call_ids_are_exclusive_even_across_thread_locks(stores):
    async def insert(name):
        async with stores.thread_transaction("a", name) as tx:
            won = await tx.tool_calls.insert_if_absent(call(name))
            await asyncio.sleep(0)
            return won

    winners = await asyncio.gather(insert("one"), insert("two"))
    assert sum(winners) == 1
    owner = "one" if winners[0] else "two"
    assert await stores.tool_calls.get("id") == call(owner)
    assert await stores.tool_calls.update_status(
        "id", ToolCallStatus.COMPLETED, result={"result": "winner"}
    )
    with pytest.raises(ValueError, match="already in use"):
        await stores.tool_calls.save(call("third"))
    with pytest.raises(ValueError, match="already in use"):
        await stores.messages.append_assistant_with_tool_calls(
            "a",
            "third",
            "turn",
            Message(role="assistant", content="foreign"),
            [replace(call("third"), id="first"), call("third")],
        )
    assert await stores.messages.list_for_thread("a", "third") == []
    with pytest.raises(KeyError):
        await stores.tool_calls.get("first")
    assert (await stores.tool_calls.get("id")).result == {"result": "winner"}


async def test_aborting_call_insert_returns_its_id(stores):
    with pytest.raises(asyncio.CancelledError):
        async with stores.thread_transaction("a", "one") as tx:
            assert await tx.tool_calls.insert_if_absent(call("one"))
            raise asyncio.CancelledError
    assert await stores.tool_calls.insert_if_absent(call("two"))
    assert await stores.tool_calls.get("id") == call("two")


async def test_reused_provider_ids_still_pair_every_result_on_every_thread(stores):
    shared = replace(_tool_call("echo"), id="z")
    second = replace(_tool_call("echo"), id="a")
    reply = FakeResponse(tool_calls=[shared, second])
    runtime = LocalThreadRuntime(context(stores, FakeLLM([reply] * 6), [_EchoTool()]))
    used = set()
    for thread in ("original", "other"):
        outcome = await runtime.run(ThreadInput("a", thread, max_turns_per_run=3))
        assert outcome.outcome == RunOutcome.EXHAUSTED
        rows = await stores.messages.list_for_thread("a", thread)
        calls = [tc.id for row in rows for tc in row.tool_calls or []]
        results = [row.tool_call_id for row in rows if row.role == "tool"]
        assert len(set(calls)) == len(results) == 6
        assert set(calls) == set(results)
        assert not used.intersection(calls)
        if thread == "original":
            assert calls[:2] == ["z", "a"]
        used.update(calls)
    assert (shared.id, second.id) == ("z", "a")


@pytest.mark.parametrize("bad", ["same", " "])
async def test_ambiguous_response_is_rejected_as_a_unit(stores, bad):
    first = replace(_tool_call("echo"), id="same")
    response = FakeResponse(tool_calls=[first, replace(first, id=bad)])
    runtime = LocalThreadRuntime(context(stores, FakeLLM([response]), [_EchoTool()]))
    result = await runtime.run(ThreadInput("a", "t"))
    assert result.outcome == RunOutcome.FAILED
    assert "unique and nonempty" in (result.stop_reason or "")
    assert not await stores.messages.list_for_thread("a", "t")
    with pytest.raises(KeyError):
        await stores.tool_calls.get("same")


async def test_unresolved_remapped_call_blocks_the_next_reuse(stores):
    await stores.tool_calls.save(call("unrelated"))
    payload = RunTurnInput("a", "t", "r", "turn", 1)
    request = Message(role="assistant", tool_calls=[replace(_tool_call("echo"), id="id")])
    async with stores.thread_transaction("a", "t") as tx:
        _, [previous] = await allocate_calls(tx, payload, request)
        assert previous.id != "id"
        effect = await interrupt(tx, replace(previous, status=ToolCallStatus.RUNNING))
        assert effect and effect.state == EffectState.UNRESOLVED
        assert await tx.tool_calls.update_status(previous.id, ToolCallStatus.FAILED)
    with pytest.raises(ValueError, match="unresolved effect"):
        async with stores.thread_transaction("a", "t") as tx:
            await allocate_calls(tx, replace(payload, turn_id="next", turn_index=2), request)
    assert len(await stores.tool_calls.get_by_run("r")) == 1
