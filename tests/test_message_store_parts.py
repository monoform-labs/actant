"""Multimodal messages round-trip through the parts-based ``MessageStore``."""

from __future__ import annotations

import json

import pytest

from actant.runtime.stores import RuntimeStores
from actant.infra.blocks import AssetBlock, Block, TextBlock
from actant.tools.base import ToolResult
from actant.llm.messages import Message, ToolCall, ToolCallFunction


@pytest.mark.asyncio
async def test_append_user_string_round_trips(stores: RuntimeStores) -> None:
    store = stores.messages
    await store.append_user("agent_1", "thread_x", "hello world")

    [message] = await store.list_for_thread("agent_1", "thread_x")
    assert message.role == "user"
    assert message.content == "hello world"


@pytest.mark.asyncio
async def test_append_user_multimodal_round_trips(stores: RuntimeStores) -> None:
    store = stores.messages
    blocks: list[Block] = [
        TextBlock(text="describe this"),
        AssetBlock(storage_key="user_uploads/abc/xyz", mime="image/png"),
    ]

    await store.append_user("agent_1", "thread_x", blocks)
    [message] = await store.list_for_thread("agent_1", "thread_x")
    assert message.role == "user"
    assert message.content == blocks


@pytest.mark.asyncio
async def test_append_assistant_with_text_and_tool_calls_round_trips(
    stores: RuntimeStores,
) -> None:
    store = stores.messages
    assistant = Message(
        role="assistant",
        content="let me check that",
        tool_calls=[
            ToolCall(
                id="tc_1",
                function=ToolCallFunction(name="lookup", arguments='{"q": "weather"}'),
            )
        ],
    )

    await store.append_assistant("agent_1", "thread_x", "turn_1", assistant)
    [reconstructed] = await store.list_for_thread("agent_1", "thread_x")
    assert reconstructed.role == "assistant"
    assert reconstructed.content == "let me check that"
    assert reconstructed.tool_calls is not None
    assert reconstructed.tool_calls[0].id == "tc_1"


@pytest.mark.asyncio
async def test_append_tool_result_string_round_trips_legacy_shape(stores: RuntimeStores) -> None:
    store = stores.messages
    await store.append_tool_result(
        "agent_1",
        "thread_x",
        "turn_1",
        "tc_1",
        "lookup",
        {"output": "ok", "metadata": {"exit_code": 0}},
    )
    [message] = await store.list_for_thread("agent_1", "thread_x")
    assert message.role == "tool"
    assert message.tool_call_id == "tc_1"
    assert message.content == json.dumps({"output": "ok", "metadata": {"exit_code": 0}})


@pytest.mark.asyncio
async def test_append_tool_result_with_content_blocks_round_trips_multimodal(
    stores: RuntimeStores,
) -> None:
    store = stores.messages
    blocks = [
        TextBlock(text="rendered the floorplan"),
        AssetBlock(storage_key="agent_artifacts/render-1.png", mime="image/png"),
    ]
    result = ToolResult(output="ok", metadata={"width": 1024}, content_blocks=blocks).to_dict()

    await store.append_tool_result("agent_1", "thread_x", "turn_1", "tc_1", "render", result)
    [message] = await store.list_for_thread("agent_1", "thread_x")
    assert message.role == "tool"
    assert message.tool_call_id == "tc_1"
    assert message.content == blocks


@pytest.mark.asyncio
async def test_append_tool_result_is_idempotent_per_tool_call_id(stores: RuntimeStores) -> None:
    """Two tool-result writes for the same tool_call_id collapse into
    one persisted message — same guarantee the SQL backends provide
    via the unique-by-(thread, tool_call_id) lookup."""
    store = stores.messages
    await store.append_tool_result(
        "agent_1", "thread_x", "turn_1", "tc_1", "lookup", {"output": "first"}
    )
    await store.append_tool_result(
        "agent_1", "thread_x", "turn_1", "tc_1", "lookup", {"output": "second"}
    )

    messages = await store.list_for_thread("agent_1", "thread_x")
    tool_messages = [m for m in messages if m.role == "tool"]
    assert len(tool_messages) == 1
    assert tool_messages[0].content == json.dumps({"output": "first"})


@pytest.mark.asyncio
async def test_thread_round_trip_preserves_message_order(stores: RuntimeStores) -> None:
    """Full conversation round-trip — user → assistant + tool_calls →
    tool result → user. The order matters because the LLM context build
    depends on it."""
    store = stores.messages

    await store.append_user("agent_1", "thread_x", "hi")
    await store.append_assistant(
        "agent_1",
        "thread_x",
        "turn_1",
        Message(
            role="assistant",
            content="thinking",
            tool_calls=[
                ToolCall(
                    id="tc_1",
                    function=ToolCallFunction(name="echo", arguments='{"x": 1}'),
                )
            ],
        ),
    )
    await store.append_tool_result(
        "agent_1", "thread_x", "turn_1", "tc_1", "echo", {"output": "x=1"}
    )
    await store.append_user("agent_1", "thread_x", "thanks")

    messages = await store.list_for_thread("agent_1", "thread_x")
    assert [m.role for m in messages] == ["user", "assistant", "tool", "user"]


async def test_a_transcript_is_one_agents_on_one_thread(stores: RuntimeStores) -> None:
    for agent, thread in (("a", "t"), ("a", "u"), ("b", "t")):
        await stores.messages.append_user(agent, thread, f"{agent} {thread}")
    assert [m.content for m in await stores.messages.list_for_thread("a", "t")] == ["a t"]
    assert await stores.messages.list_for_thread("a", "never") == []
