"""Append callers receive the same durable identity that a later reader observes."""

import json

import pytest

from actant.llm.messages import Message
from actant.tools.calls import ToolCallRecord

KEY = "a", "t"


@pytest.mark.parametrize("batch", [False, True])
async def test_append_never_returns_the_providers_message_id(stores, batch):
    proposed = Message(role="assistant", content="text", id="upstream")
    async with stores.thread_transaction(*KEY) as tx:
        first = await tx.messages.append_user(*KEY, "before", turn_id="turn")
        if batch:
            record = await tx.messages.append_assistant_with_tool_calls(
                *KEY,
                "turn",
                proposed,
                [ToolCallRecord("c", "g", "r", *KEY, "turn", 1, "echo", {})],
            )
        else:
            record = await tx.messages.append_assistant(*KEY, "turn", proposed)
    assert proposed.id == "upstream"
    record.message.content = "changed"
    user, reply = await stores.messages.list_for_thread(*KEY)
    assert reply.content == "text"
    assert record.id == record.message.id == reply.id != "upstream"
    assert first.id == first.message.id == user.id


@pytest.mark.parametrize("value", [{"ok": True}, "yes", ["item", 0], None])
async def test_result_append_retry_and_transcript_agree_on_tool_and_payload(stores, value):
    original = await stores.messages.append_tool_result(*KEY, "turn", "call", "echo", value)
    retried = await stores.messages.append_tool_result(*KEY, "turn", "call", "echo", {"other": 2})
    [stored] = await stores.messages.list_for_thread(*KEY)
    expected = value if isinstance(value, dict) else {"value": value}
    for message in [original.message, retried.message, stored]:
        assert isinstance(message.content, str)
        assert json.loads(message.content) == expected
        assert message.tag == "tool:echo"
        assert original.id == retried.id == message.id == stored.id


async def test_non_serializable_result_cannot_leave_a_partial_message(stores):
    with pytest.raises((TypeError, ValueError)):
        await stores.messages.append_tool_result(*KEY, "turn", "id", "echo", object())
    assert not await stores.messages.list_for_thread(*KEY)
