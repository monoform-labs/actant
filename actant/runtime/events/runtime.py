"""One activity-scoped publisher for lifecycle and provider streaming events."""

import asyncio
from dataclasses import dataclass, field
from typing import cast
from actant.infra.blocks import BLOCKS, Block, CompactionBlock
from actant.core import JSONObject, JSONValue
from actant.llm.messages import Message
from actant.tools.base import ToolResult
from actant.runtime.events.publisher import EventSink
from actant.runtime.events.streaming import StreamListener


#: Held text this long is sent without waiting out the interval.
_HOLD_CHARS = 8 * 1024


@dataclass
class _Held:
    """Deltas of one kind that follow each other, not sent yet."""

    event_type: str
    data: JSONObject
    parts: list[str] = field(default_factory=list)
    size: int = 0


class RuntimeEvents(StreamListener):
    def __init__(self, thread_id: str, sink: EventSink, *, stream_interval_s: float = 0) -> None:
        self.thread_id = thread_id
        self.sink = sink
        self.stream_interval_s = stream_interval_s
        self._held: _Held | None = None
        self._sending = asyncio.Lock()
        self._timer: asyncio.Task[None] | None = None

    async def emit(self, event_type: str, data: JSONObject) -> None:
        """Send an event, after the text streamed before it."""
        await self._flush()
        await self._send(event_type, data)

    async def _hold(self, event_type: str, data: JSONObject, delta: str) -> None:
        if self.stream_interval_s == 0:
            return await self._send(event_type, {**data, "delta": delta})
        held = self._held
        if held is None or (held.event_type, held.data) != (event_type, data):
            await self._flush()
            held = self._held = _Held(event_type, data)
            self._timer = asyncio.create_task(self._flush_later(held))
        held.parts.append(delta)
        held.size += len(delta)
        if held.size >= _HOLD_CHARS:
            await self._flush()

    async def _flush_later(self, held: _Held) -> None:
        await asyncio.sleep(self.stream_interval_s)
        if self._held is held:
            await self._flush()

    async def _flush(self) -> None:
        async with self._sending:  # what is being sent goes first
            held, self._held = self._held, None
            if held is not None:
                await self._send(held.event_type, {**held.data, "delta": "".join(held.parts)})

    async def _send(self, event_type: str, data: JSONObject) -> None:
        await self.sink.publish(
            f"thread:{self.thread_id}",
            {
                "type": event_type,
                "thread_id": self.thread_id,
                "data": data,
            },
        )

    async def on_user_message(self, content: str | list[Block]) -> None:
        if isinstance(content, list):
            content = BLOCKS.dump_python(content, mode="json")
        await self.emit("user_message", {"content": cast(JSONValue, content)})

    async def on_assistant_message(self, message: Message) -> None:
        tool_calls = cast(list[JSONValue], [tc.to_dict() for tc in (message.tool_calls or [])])
        payload: JSONObject = {
            "content": cast(JSONValue, message.to_dict()["content"]),
            "thought_summary": message.thought_summary,
            "tool_calls": tool_calls,
        }
        await self.emit("assistant_message", payload)

    async def on_turn_start(self, turn: int, turn_id: str | None = None) -> None:
        payload: JSONObject = {"turn": turn}
        if turn_id is not None:
            payload["turn_id"] = turn_id
            payload["turn_uid"] = turn_id
        await self.emit("turn_start", payload)

    async def on_tool_call(self, tool_call_id: str, name: str, args: JSONObject) -> None:
        await self.emit("tool_call", {"tool_call_id": tool_call_id, "name": name, "args": args})

    async def on_tool_result(
        self, tool_call_id: str, result: ToolResult, turn_id: str | None = None
    ) -> None:
        payload: JSONObject = {
            "tool_call_id": tool_call_id,
            "output": str(result.output) if result.output is not None else None,
            "error": result.error,
            "result": cast(JSONValue, {"result": result.output, **result.to_dict()}),
        }
        if turn_id is not None:
            payload["turn_id"] = turn_id
            payload["turn_uid"] = turn_id
        await self.emit("tool_result", payload)

    async def on_tool_waiting(
        self,
        tool_call_id: str,
        prompt: str,
        turn_id: str | None = None,
        wait_request: JSONObject | None = None,
    ) -> None:
        payload: JSONObject = {"tool_call_id": tool_call_id, "prompt": prompt}
        if wait_request is not None:
            payload["wait_request"] = wait_request
            kind = wait_request.get("kind")
            payload["wait_kind"] = kind if isinstance(kind, str) else None
            wait_payload = wait_request.get("payload")
            payload["wait_payload"] = wait_payload if isinstance(wait_payload, dict) else {}
        if turn_id is not None:
            payload["turn_id"] = turn_id
            payload["turn_uid"] = turn_id
        await self.emit("tool_waiting", payload)

    async def on_tool_resolved(
        self, tool_call_id: str, result: ToolResult, turn_id: str | None = None
    ) -> None:
        payload: JSONObject = {
            "tool_call_id": tool_call_id,
            "output": str(result.output) if result.output is not None else None,
            "result": cast(JSONValue, {"result": result.output, **result.to_dict()}),
        }
        if turn_id is not None:
            payload["turn_id"] = turn_id
            payload["turn_uid"] = turn_id
        await self.emit("tool_resolved", payload)

    async def on_complete(self, success: bool, reason: str, message: str) -> None:
        await self.emit(
            "complete",
            {"success": success, "reason": reason, "message": message},
        )

    async def on_context_compacted(self, message_id: str, block: CompactionBlock) -> None:
        await self.emit(
            "context_compacted",
            {"message_id": message_id, **block.model_dump(mode="json", exclude={"type"})},
        )

    async def on_error(self, error: Exception) -> None:
        await self.emit("error", {"message": str(error)})

    async def on_text_delta(self, delta: str) -> None:
        await self._hold("text_delta", {}, delta)

    async def on_thinking_delta(self, delta: str) -> None:
        await self._hold("thinking_delta", {}, delta)

    async def on_tool_call_start(self, tool_call_id: str, name: str) -> None:
        await self.emit("tool_call_start", {"tool_call_id": tool_call_id, "name": name})

    async def on_tool_call_args_delta(self, tool_call_id: str, delta: str) -> None:
        await self._hold("tool_call_args_delta", {"tool_call_id": tool_call_id}, delta)

    async def on_tool_call_args_complete(self, tool_call_id: str) -> None:
        await self.emit("tool_call_args_complete", {"tool_call_id": tool_call_id})

    async def on_usage(self, response_id: str, model: str, usage: JSONObject, status: str) -> None:
        await self.emit(
            "model_usage",
            {"response_id": response_id, "model": model, "usage": usage, "status": status},
        )

    async def on_stream_reset(self) -> None:
        self._held = None
        await self.emit("stream_reset", {})
