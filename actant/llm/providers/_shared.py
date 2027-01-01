"""Helpers two or more provider adapters use."""

from __future__ import annotations

import json
import logging
import os
import uuid
from collections.abc import Collection, Sequence
from typing import NoReturn

from actant.infra.blocks import (
    AssetBlock,
    CompactionBlock,
)
from actant.llm.base import ThinkingLevel
from actant.llm.messages import Message, ToolCall

#: A content block in a provider's own request shape.
WireBlock = dict[str, object]
logger = logging.getLogger(__name__)

TOOL_OUTPUT_UNAVAILABLE = (
    "No output was recorded for this tool call. It may or may not have taken effect. "
    "Check its effects before retrying; do not assume success."
)


def env_api_key(name: str, explicit: str | None = None) -> str:
    key = explicit or os.environ.get(name)
    if not key:
        raise RuntimeError(f"{name} is required for this provider adapter.")
    return key


def checked_thinking(
    model_id: str, level: ThinkingLevel, known: Collection[ThinkingLevel]
) -> ThinkingLevel:
    """``level``, refused when it is not one ``model_id`` is known to take."""
    if level not in known:
        raise ValueError(
            f"{model_id} is not known to take thinking level {level!r}: use one of {list(known)}"
        )
    return level


def unresolved(block: AssetBlock | CompactionBlock) -> NoReturn:
    if isinstance(block, CompactionBlock):
        raise ValueError("a compaction message reached a provider: build the model's view first")
    raise ValueError(
        f"asset {block.storage_key!r} reached a provider unresolved: run prepare_messages first"
    )


def sanitize_tool_messages(
    messages: Sequence[Message | dict[str, object]],
) -> list[Message]:
    """Messages every adapter can send: tool calls and results paired by id."""
    sanitized: list[Message] = []
    pending_ids: list[str] = []

    for raw_message in messages:
        message = Message.from_raw(raw_message)
        if message.role == "assistant" and message.tool_calls is not None:
            normalized_tool_calls: list[ToolCall] = []
            for raw_tool_call in message.tool_calls:
                tool_call = ToolCall.from_raw(raw_tool_call)
                if not tool_call.id:
                    tool_call.id = f"call_{uuid.uuid4().hex}"
                pending_ids.append(tool_call.id)
                normalized_tool_calls.append(tool_call)
            message.tool_calls = normalized_tool_calls
        elif message.role == "tool":
            tool_call_id = message.tool_call_id or ""
            if tool_call_id:
                if pending_ids and pending_ids[0] == tool_call_id:
                    pending_ids.pop(0)
                elif tool_call_id in pending_ids:
                    pending_ids.remove(tool_call_id)
            elif pending_ids:
                message.tool_call_id = pending_ids.pop(0)
            else:
                message.tool_call_id = f"call_{uuid.uuid4().hex}"
        sanitized.append(message)

    # A real result anywhere in the request wins; a call with none (e.g. its turn was
    # cancelled) gets an explicit interrupted output, and duplicate results are sent once.
    answered = {message.tool_call_id for message in sanitized if message.role == "tool"}
    paired: list[Message] = []
    sent: set[str | None] = set()
    for message in sanitized:
        if message.role == "tool":
            if message.tool_call_id in sent:
                continue
            sent.add(message.tool_call_id)
        paired.append(message)
        paired.extend(
            _interrupted(call) for call in message.tool_calls or [] if call.id not in answered
        )
    return paired


def _interrupted(call: ToolCall) -> Message:
    logger.warning("tool output unavailable call_id=%s tool=%s", call.id, call.function.name)
    return Message(
        role="tool",
        tool_call_id=call.id,
        name=call.function.name,
        content=json.dumps({"status": "interrupted", "error": TOOL_OUTPUT_UNAVAILABLE}),
    )
