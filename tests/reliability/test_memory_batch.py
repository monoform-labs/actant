"""An exception while manufacturing an append result must leave no partial batch."""

import pytest

from actant.llm.messages import Message
from actant.runtime.stores import InMemoryMessageStore, InMemoryRuntimeStores
from actant.tools.calls import ToolCallRecord


async def test_failed_assistant_snapshot_cannot_publish_a_call_without_its_message():
    class Unstable:
        copies = 0

        def __deepcopy__(self, memo):
            self.copies += 1
            if self.copies > 1:
                raise ValueError("lost snapshot")
            return self

    stores = InMemoryRuntimeStores()
    call = ToolCallRecord("id", "group", "run", "a", "t", "turn", 1, "look", {})
    reply = Message(role="assistant", content="text", reasoning_items=[Unstable()])
    with pytest.raises(ValueError, match="lost snapshot"):
        await stores.messages.append_assistant_with_tool_calls("a", "t", "turn", reply, [call])
    assert not await stores.messages.list_for_thread("a", "t")
    assert not await stores.tool_calls.get_by_run("run")
    assert not stores.messages._turns
    await stores.messages.append_assistant_with_tool_calls(
        "a", "t", "turn", Message(role="assistant", content="retry"), [call]
    )
    assert len(await stores.tool_calls.get_by_run("run")) == 1
    assert len(await stores.messages.list_for_turn("a", "t", "turn")) == 1


async def test_standalone_message_store_cannot_silently_drop_a_call_batch():
    messages = InMemoryMessageStore()
    call = ToolCallRecord("id", "group", "run", "a", "t", "turn", 1, "look", {})
    reply = Message(role="assistant", content="text")
    with pytest.raises(RuntimeError, match="InMemoryRuntimeStores"):
        await messages.append_assistant_with_tool_calls("a", "t", "turn", reply, [call])
    assert not await messages.list_for_thread("a", "t")
