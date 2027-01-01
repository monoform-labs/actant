"""OpenAI Responses API adapter."""

from __future__ import annotations

import asyncio
import logging
import random
import uuid
from collections.abc import AsyncIterator, Mapping, Sequence
from enum import StrEnum
from typing import TYPE_CHECKING, Protocol, cast

import httpx
import openai
from openai.lib.streaming.responses import (
    AsyncResponseStream,
    ResponseStreamEvent,
)
from openai.types.responses import Response, ResponseErrorEvent
from openai.types.responses.response_create_params import (
    ResponseCreateParamsBase,
)
from openai.types.responses.response_includable import ResponseIncludable
from openai.types.responses.response_input_param import ResponseInputParam
from openai.types.responses.tool_param import ToolParam
from openai.types.shared_params.reasoning import Reasoning

from actant.infra.blocks import (
    AssetBlock,
    CompactionBlock,
    InlineImageBlock,
    PromptBlock,
    TextBlock,
    UrlImageBlock,
)
from actant.core import JSONObject
from actant.llm.arguments import parse_arguments
from actant.llm.base import THINKING_LEVELS, ThinkingLevel
from actant.llm.errors import StreamCancelled
from actant.llm.messages import Message, ToolCall, ToolCallFunction
from actant.llm.providers._shared import (
    WireBlock,
    checked_thinking,
    env_api_key,
    sanitize_tool_messages,
    unresolved,
)
from actant.llm.rate_limit import RateLimiter

if TYPE_CHECKING:
    from actant.runtime.events.streaming import StreamListener

logger = logging.getLogger(__name__)

REASONING_MODELS = ("gpt-6", "gpt-5", "o1", "o3", "o4")
#: The most input a GPT-6 model takes, below its 1,050,000-token window.
GPT_6_INPUT_TOKENS = 922_000
ToolSchema = dict[str, object]
RequestParams = ResponseCreateParamsBase


class _ToolStreamState(Protocol):
    ids_by_key: dict[str, str]
    names_by_id: dict[str, str]
    started: set[str]


def normalize_json_schema(schema: object) -> object:
    if not isinstance(schema, dict):
        return schema

    result: dict[str, object] = {}
    for key, value in schema.items():
        if key == "prefixItems":
            if value and isinstance(value, list):
                result["items"] = normalize_json_schema(value[0])
            continue
        if key == "$defs" and isinstance(value, dict):
            result[key] = {k: normalize_json_schema(v) for k, v in value.items()}
        elif isinstance(value, dict):
            result[key] = normalize_json_schema(value)
        elif isinstance(value, list):
            result[key] = [normalize_json_schema(item) for item in value]
        else:
            result[key] = value
    return result


def convert_image_source(block: InlineImageBlock | UrlImageBlock) -> WireBlock:
    """An image as an OpenAI Responses ``input_image``."""
    if isinstance(block, UrlImageBlock):
        url = block.url
    else:
        url = f"data:{block.source.media_type};base64,{block.source.data}"
    return {"type": "input_image", "image_url": url, "detail": "high"}


def content_to_openai_user_parts(
    content: str | list[PromptBlock] | None,
) -> list[WireBlock]:
    if content is None:
        return [{"type": "input_text", "text": ""}]
    if isinstance(content, str):
        return [{"type": "input_text", "text": content}]

    parts: list[WireBlock] = []
    for block in content:
        if isinstance(block, TextBlock):
            parts.append({"type": "input_text", "text": block.text})
        elif isinstance(block, AssetBlock | CompactionBlock):
            unresolved(block)
        else:
            parts.append(convert_image_source(block))
    return parts or [{"type": "input_text", "text": ""}]


#: Images one request may carry: OpenAI documents 1,500.
OPENAI_REQUEST_IMAGES = 1_500


class OpenAIProvider:
    """LLMClient implementation for OpenAI's Responses API.

    ``idle_s`` bounds opening a stream and silences while a message or tool call is
    streaming; ``reasoning_idle_s`` bounds silences outside an open output item, where
    a reasoning model legitimately emits nothing; ``turn_s`` bounds the whole call,
    including retries. Only transient failures retry: timeouts, connection errors,
    408/409/429/5xx, server or rate-limit error codes, a stream error naming no code,
    OpenAI timing out fetching an image URL, and a stream that closes before a terminal
    event. ``cache_key`` is sent as ``prompt_cache_key`` on every request: requests that share
    a prefix and a key reach the cache that holds it. Empty: none sent. OpenAI
    refuses a key over 64 characters.
    """

    def __init__(
        self,
        model_id: str,
        *,
        api_key: str | None = None,
        thinking_level: ThinkingLevel = "medium",
        client: openai.AsyncOpenAI | None = None,
        rate_limiter: RateLimiter | None = None,
        idle_s: float = 60.0,
        reasoning_idle_s: float = 180.0,
        turn_s: float = 240.0,
        attempts: int = 3,
        context_window_tokens: int | None = None,
        max_images_per_request: int | None = None,
        cache_key: str = "",
    ) -> None:
        self.model_id = model_id
        self.cache_key = cache_key
        gpt_6 = model_id.startswith("gpt-6")
        # OpenAI's own limits; a gateway that takes less is given its own.
        self.context_window_tokens: int | None = context_window_tokens or (
            GPT_6_INPUT_TOKENS if gpt_6 else None
        )
        self.max_images_per_request: int | None = max_images_per_request or OPENAI_REQUEST_IMAGES
        self.thinking_level: ThinkingLevel = checked_thinking(
            model_id, thinking_level, THINKING_LEVELS if gpt_6 else ("low", "medium", "high")
        )
        # This provider owns retries; SDK retries would stack under each attempt.
        self.client = (
            client.with_options(max_retries=0)
            if client is not None
            else openai.AsyncOpenAI(api_key=env_api_key("OPENAI_API_KEY", api_key), max_retries=0)
        )
        self._rate_limiter = rate_limiter
        if idle_s <= 0 or reasoning_idle_s <= 0 or turn_s <= 0 or attempts < 1:
            raise ValueError("idle_s, reasoning_idle_s, turn_s and attempts must be positive")
        self.idle_s, self.reasoning_idle_s = idle_s, reasoning_idle_s
        self.turn_s, self.attempts = turn_s, attempts

    def _is_reasoning_model(self) -> bool:
        return any(self.model_id.startswith(prefix) for prefix in REASONING_MODELS)

    @staticmethod
    def convert_tools(tools: list[dict]) -> list[ToolSchema]:
        responses_tools: list[ToolSchema] = []
        for tool in tools or []:
            function = tool.get("function") if isinstance(tool, dict) else None
            if not isinstance(function, dict):
                continue
            responses_tools.append(
                {
                    "type": "function",
                    "name": function.get("name", ""),
                    "description": function.get("description", ""),
                    "parameters": normalize_json_schema(function.get("parameters", {})),
                    "strict": False,
                }
            )
        return responses_tools

    @classmethod
    def convert_messages(cls, messages: Sequence[Message]) -> list[ToolSchema]:
        items: list[ToolSchema] = []
        for message in messages:
            if message.role == "user":
                items.append(
                    {
                        "type": "message",
                        "role": "user",
                        "content": content_to_openai_user_parts(message.content),
                    }
                )
            elif message.role == "assistant":
                items.extend(cls._convert_assistant_message(message))
            elif message.role == "tool":
                items.append(cls._convert_tool_message(message))
        return items

    @staticmethod
    def _convert_assistant_message(message: Message) -> list[ToolSchema]:
        items: list[ToolSchema] = []
        if message.reasoning_items is not None:
            # its own reasoning items only; another provider's turn may sit in the same thread
            items.extend(
                cast(ToolSchema, item)
                for item in message.reasoning_items
                if isinstance(item, dict) and item.get("type") == "reasoning"
            )
        for tool_call in message.tool_calls or []:
            call_id = tool_call.id or f"call_{uuid.uuid4().hex}"
            items.append(
                {
                    "type": "function_call",
                    "call_id": call_id,
                    "name": tool_call.function.name,
                    "arguments": tool_call.function.arguments,
                }
            )
        if message.content:
            items.append(
                {
                    "type": "message",
                    "role": "assistant",
                    "content": [{"type": "output_text", "text": message.content}],
                }
            )
        return items

    @staticmethod
    def _convert_tool_message(message: Message) -> ToolSchema:
        # Images go inside the output, in block order, so each stays beside its caption.
        parts = content_to_openai_user_parts(message.content)
        texts = [str(part["text"]) for part in parts if part["type"] == "input_text"]
        return {
            "type": "function_call_output",
            "call_id": message.tool_call_id or f"call_{uuid.uuid4().hex}",
            "output": "\n".join(texts) if len(texts) == len(parts) else parts,
        }

    @property
    def cache_key(self) -> str:
        return self._cache_key

    @cache_key.setter
    def cache_key(self, key: str) -> None:
        # refused here, where it is set, not by OpenAI's 400 on the first request
        if len(key) > 64:
            raise ValueError(f"cache_key is {len(key)} characters; OpenAI allows 64")
        self._cache_key = key

    def _request_params(
        self, system: str, messages: Sequence[Message], tools: list[dict]
    ) -> RequestParams:
        params: RequestParams = {
            "model": self.model_id,
            "instructions": system,
            "input": cast(
                ResponseInputParam,
                self.convert_messages(sanitize_tool_messages(messages)),
            ),
            "store": False,
        }
        if self.cache_key:
            params["prompt_cache_key"] = self.cache_key
        converted_tools = self.convert_tools(tools)
        if converted_tools:
            params["tools"] = cast(list[ToolParam], converted_tools)
        if self._is_reasoning_model():
            params["reasoning"] = cast(
                Reasoning,
                {
                    "effort": self.thinking_level,
                    "summary": "auto",
                },
            )
            params["include"] = cast(
                list[ResponseIncludable],
                ["reasoning.encrypted_content"],
            )
        return params

    async def complete(
        self,
        system: str,
        messages: Sequence[Message],
        tools: list[dict],
        listener: "StreamListener | None" = None,
        *,
        allowed_tools: tuple[str, ...] = (),
        max_output_tokens: int | None = None,
    ) -> Message:
        # One budget includes every retry, backoff, and rate-limiter wait.
        # An outer activity deadline must not silently multiply by attempts.
        async with asyncio.timeout(self.turn_s) as budget:
            return await self._complete(
                system, messages, tools, listener, allowed_tools, max_output_tokens, budget
            )

    async def _complete(
        self,
        system: str,
        messages: Sequence[Message],
        tools: list[dict],
        listener: "StreamListener | None",
        allowed_tools: tuple[str, ...],
        max_output_tokens: int | None = None,
        budget: asyncio.Timeout | None = None,
    ) -> Message:
        params = self._request_params(system, messages, tools)
        if max_output_tokens is not None:
            params["max_output_tokens"] = max_output_tokens
        if allowed_tools:
            params["tool_choice"] = {
                "type": "allowed_tools",
                "mode": "required",
                "tools": [{"type": "function", "name": name} for name in allowed_tools],
            }
        estimated = self._estimate_tokens(messages, params)
        for attempt in range(self.attempts):
            if attempt and listener is not None:
                await listener.on_stream_reset()
            try:
                return await self._reserved_attempt(params, listener, estimated)
            except Exception as error:
                if not _is_transient(error) or attempt + 1 == self.attempts:
                    raise
                logger.warning(
                    "model attempt failed: %s; retry %d/%d",
                    error,
                    attempt + 1,
                    self.attempts,
                )
                retry_after = (
                    _parse_retry_after(error) if isinstance(error, openai.RateLimitError) else None
                )
                wait = max(0, retry_after or 0) + random.uniform(0, min(30, 2**attempt))
                ends = budget.when() if budget is not None else None
                if ends is not None and asyncio.get_running_loop().time() + wait >= ends:
                    # The budget would run out during the wait: the caller gets this
                    # failure, not a TimeoutError that hides it.
                    raise
                await asyncio.sleep(wait)
        raise AssertionError("unreachable")

    async def _reserved_attempt(
        self,
        params: RequestParams,
        listener: "StreamListener | None",
        estimated: int,
    ) -> Message:
        # Every attempt is a request the server counts, so each one takes its
        # own reservation. A failed attempt keeps its estimate unless the
        # server reported what it actually consumed.
        if self._rate_limiter is None:
            return (await self._stream_attempt(params, listener))[0]
        async with self._rate_limiter.reserve(estimated) as reservation:
            try:
                message, actual = await self._stream_attempt(params, listener)
            except StreamInterrupted as error:
                if error.tokens is not None:
                    reservation.record_actual(error.tokens)
                raise
            reservation.record_actual(actual)
            return message

    async def _stream_attempt(
        self,
        params: RequestParams,
        listener: "StreamListener | None",
    ) -> tuple[Message, int]:
        manager = self.client.responses.stream(**params)
        # Each bound is a nested ``asyncio.timeout``, never ``asyncio.wait_for``: on
        # Python 3.11, ``wait_for`` returns the inner result when the turn budget's
        # cancel lands just as an event arrives, so the cancel is lost and a busy
        # stream runs on past ``turn_s``.
        async with asyncio.timeout(self.idle_s):
            stream = await manager.__aenter__()
        try:
            answer = await self._read_stream(stream, listener)
        finally:
            await manager.__aexit__(None, None, None)
        if isinstance(answer, ToolCall):
            return Message(role="assistant", tool_calls=[answer]), 0
        return await self._answer(answer, listener)

    async def _read_stream(
        self, stream: AsyncResponseStream[None], listener: "StreamListener | None"
    ) -> Response | ToolCall:
        """The completed response, or the one tool call its stream stalled in."""
        tool_stream_state = _OpenAIToolStreamState()
        events = stream.__aiter__()
        stalled = _StalledCall()
        emitting = False
        # A gateway may fail a filtered request with ``response.failed`` (no error), then an
        # ``error`` event naming why: the failure is raised at that event or stream end.
        failed: Response | None = None
        while (event := await self._next_event(events, emitting)) is not None:
            if failed is not None and event.type != "error":
                continue
            if listener is not None and listener.cancel_requested():
                raise StreamCancelled
            if event.type == "response.output_item.added":
                emitting = event.item.type in ("message", "function_call")
                if event.item.type == "function_call":
                    stalled.open(event.item, event.output_index)
            elif event.type == "response.output_item.done":
                emitting = False
                stalled.close(event.output_index)
            elif event.type == "error":
                raise _stream_error(event)
            elif event.type == "response.failed" and event.response.error is None:
                failed = event.response
            elif event.type == "response.failed" or event.type == "response.incomplete":
                raise _unfinished(event.response)
            elif event.type == "response.function_call_arguments.delta":
                call = stalled.feed(event.item_id, event.output_index, event.delta or "")
                if call is not None:
                    return call
            if listener is not None:
                await _forward_stream_event(event, listener, tool_stream_state)
        if failed is not None:
            raise _unfinished(failed)
        return await self._completed(stream)

    async def _next_event(
        self, events: AsyncIterator[ResponseStreamEvent[None]], emitting: bool
    ) -> ResponseStreamEvent[None] | None:
        """The next event, or ``None`` at the stream's end.

        Idle bounds follow the Responses streaming contract: while a message or
        function_call item is open the model is ``emitting`` tokens, so a silence longer
        than ``idle_s`` is a dead stream. Outside one the server is queued or reasoning,
        which emits no events until a summary or item arrives, so the longer
        ``reasoning_idle_s`` applies."""
        async with asyncio.timeout(self.idle_s if emitting else self.reasoning_idle_s):
            return await anext(events, None)

    async def _completed(self, stream: AsyncResponseStream[None]) -> Response:
        try:
            async with asyncio.timeout(self.idle_s):
                response = await stream.get_final_response()
        except RuntimeError as error:
            raise StreamInterrupted(
                "stream closed without response.completed", retryable=True
            ) from error
        if response.status != "completed":
            raise _unfinished(response)
        return response

    async def _answer(
        self, response: Response, listener: "StreamListener | None"
    ) -> tuple[Message, int]:
        """The response as a message, and the tokens the server counted for it."""
        text = ""
        thought = ""
        tool_calls: list[ToolCall] = []
        reasoning_items: list[ToolSchema] = []

        for item in getattr(response, "output", []) or []:
            item_type = getattr(item, "type", None)
            if item_type == "message":
                for block in getattr(item, "content", []) or []:
                    if getattr(block, "type", None) in ("output_text", "text"):
                        text += getattr(block, "text", "") or ""
            elif item_type == "function_call":
                tool_calls.append(_function_call_to_tool_call(item))
            elif item_type == "reasoning":
                for summary in getattr(item, "summary", []) or []:
                    thought += getattr(summary, "text", "") or ""
                if reasoning_item := _extract_reasoning_item(item):
                    reasoning_items.append(reasoning_item)

        usage = getattr(response, "usage", None)
        if listener is not None and usage is not None:
            await listener.on_usage(
                response.id,
                self.model_id,
                cast(JSONObject, usage.model_dump(mode="json")),
                response.status or "unknown",
            )
        # ``cache_write_tokens`` is some gateways', beside the SDK's ``cached_tokens``.
        details = getattr(usage, "input_tokens_details", None)
        message = Message(
            role="assistant",
            content=text or None,
            tool_calls=tool_calls or None,
            thought_summary=thought or None,
            reasoning_items=cast(list[object], reasoning_items) or None,
            input_tokens=_usage_int(usage, "input_tokens"),
            output_tokens=_usage_int(usage, "output_tokens"),
            cache_read_tokens=_usage_int(details, "cached_tokens"),
            cache_write_tokens=_usage_int(details, "cache_write_tokens"),
        )
        # The limiter wants the server's own total, which includes
        # reasoning tokens the input/output split may not surface.
        actual_tokens = int(getattr(usage, "total_tokens", 0) or 0)
        return message, actual_tokens

    def _estimate_tokens(self, messages: Sequence[Message], params: RequestParams) -> int:
        # Conservative char-heuristic. ~4 chars/token is OpenAI's rule
        # of thumb; we use 3 to overestimate slightly so the bucket
        # rarely misses. Reasoning models burn additional tokens
        # internally so we double the input estimate for them.
        char_total = sum(_message_chars(m) for m in messages)
        input_estimate = (char_total // 3) + 200
        if self._is_reasoning_model():
            input_estimate *= 2
        output_ceiling = int(params.get("max_output_tokens") or 2048)
        return input_estimate + output_ceiling


class StreamInterrupted(RuntimeError):
    """A response cannot be committed because its stream did not complete.

    ``retryable`` says whether another attempt can succeed; ``tokens`` is what the
    attempt consumed when the server reported usage.
    """

    def __init__(self, message: str, *, retryable: bool, tokens: int | None = None) -> None:
        super().__init__(message)
        self.retryable = retryable
        self.tokens = tokens


class ContentBlocked(StreamInterrupted):
    """The provider's content filter refused the request's input
    (``content_policy_violation``); the same input is refused again, so it never retries."""

    def __init__(self, message: str) -> None:
        super().__init__(message, retryable=False)


class _ErrorCode(StrEnum):
    """The OpenAI error codes acted on here. Codes are its API; the messages beside them are
    prose that may change, and are never matched."""

    SERVER_ERROR = "server_error"
    RATE_LIMIT = "rate_limit_exceeded"
    IMAGE_DOWNLOAD = "failed_to_download_image"
    INVALID_VALUE = "invalid_value"
    CONTENT_POLICY = "content_policy_violation"


#: Worth another attempt; the rest describe the request.
_TRANSIENT_CODES = frozenset(
    {_ErrorCode.SERVER_ERROR, _ErrorCode.RATE_LIMIT, _ErrorCode.IMAGE_DOWNLOAD}
)
#: The ``param`` an ``INVALID_VALUE`` names when it is a picture's address.
_IMAGE_URL_PARAM = "url"


def _stream_error(event: ResponseErrorEvent) -> Exception:
    if event.code == _ErrorCode.CONTENT_POLICY:
        return ContentBlocked(event.message)
    return StreamInterrupted(
        f"stream error {event.code}: {event.message}", retryable=event.code in _TRANSIENT_CODES
    )


def _unfinished(response: Response) -> StreamInterrupted:
    """A failed, incomplete, or cancelled response. Only a failure with a transient
    error code retries: ``incomplete`` (max_output_tokens, content_filter) and
    ``cancelled`` would end the same way again."""
    error = response.error
    reason = response.incomplete_details.reason if response.incomplete_details else None
    detail = error.code if error is not None else reason
    usage = response.usage
    return StreamInterrupted(
        f"response ended with status {response.status}" + (f" ({detail})" if detail else ""),
        retryable=response.status == "failed"
        and error is not None
        and error.code in _TRANSIENT_CODES,
        tokens=usage.total_tokens if usage is not None else None,
    )


def _is_transient(error: Exception) -> bool:
    if isinstance(error, StreamInterrupted):
        return error.retryable
    if isinstance(error, openai.APIError) and _is_image_fetch_failure(error):
        return True
    if isinstance(error, openai.APIStatusError):
        return error.status_code in (408, 409, 429) or error.status_code >= 500
    if isinstance(error, (TimeoutError, openai.APIConnectionError, httpx.TransportError)):
        return True
    if isinstance(error, openai.APIError):
        # The SDK raises a bare APIError for an SSE payload carrying an ``error`` object: the
        # server accepted the request (HTTP 200) and failed it while streaming. A code or type
        # says which side is at fault; one that names neither is a server failure like a 5xx
        # (a peak-load refusal is one), worth another attempt within the budget.
        body = error.body if isinstance(error.body, Mapping) else {}
        named = {body.get("code"), body.get("type")} - {None}
        return not named or bool(named & _TRANSIENT_CODES)
    return False


def _is_image_fetch_failure(error: openai.APIError) -> bool:
    """OpenAI could not download an ``image_url``: a 400, or an error in a stream it had begun.

    Most often a timeout on OpenAI's side fetching a URL that is fine (a presigned image,
    say), and the same request succeeds again. The API gives a timeout no code of its own,
    so it cannot be told from a bad URL by its fields: both are retried, and a bad URL
    fails every attempt and raises its own error.
    """
    return error.code == _ErrorCode.INVALID_VALUE and error.param == _IMAGE_URL_PARAM


def _extract_reasoning_item(item: object) -> ToolSchema | None:
    encrypted_content = getattr(item, "encrypted_content", None)
    if not encrypted_content:
        return None
    return {
        "id": getattr(item, "id", None),
        "type": "reasoning",
        "summary": [
            {"type": getattr(s, "type", "summary_text"), "text": getattr(s, "text", "")}
            for s in getattr(item, "summary", []) or []
        ],
        "encrypted_content": encrypted_content,
    }


class _OpenAIToolStreamState:
    def __init__(self) -> None:
        self.ids_by_key: dict[str, str] = {}
        self.names_by_id: dict[str, str] = {}
        self.started: set[str] = set()


async def _forward_stream_event(
    event: object,
    listener: "StreamListener",
    state: _ToolStreamState,
) -> None:
    event_type = getattr(event, "type", None)
    if event_type == "response.output_text.delta":
        await listener.on_text_delta(getattr(event, "delta", "") or "")
        return
    if event_type == "response.reasoning_summary_text.delta":
        await listener.on_thinking_delta(getattr(event, "delta", "") or "")
        return
    if event_type == "response.output_item.added":
        item = getattr(event, "item", None)
        if getattr(item, "type", None) != "function_call":
            return
        tool_call_id = _stream_tool_call_id(item)
        tool_name = getattr(item, "name", "") or ""
        _remember_stream_tool_call(event, item, tool_call_id, tool_name, state)
        await _emit_tool_call_start(listener, tool_call_id, tool_name, state)
        return
    if event_type == "response.function_call_arguments.delta":
        tool_call_id = _lookup_stream_tool_call_id(event, state)
        if tool_call_id is None:
            return
        tool_name = state.names_by_id.get(tool_call_id, "")
        await _emit_tool_call_start(listener, tool_call_id, tool_name, state)
        await listener.on_tool_call_args_delta(tool_call_id, getattr(event, "delta", "") or "")
        return
    if event_type == "response.function_call_arguments.done":
        tool_call_id = _lookup_stream_tool_call_id(event, state)
        if tool_call_id is not None:
            await listener.on_tool_call_args_complete(tool_call_id)


async def _emit_tool_call_start(
    listener: "StreamListener",
    tool_call_id: str,
    tool_name: str,
    state: _ToolStreamState,
) -> None:
    if tool_call_id in state.started:
        return
    state.started.add(tool_call_id)
    await listener.on_tool_call_start(tool_call_id, tool_name)


def _remember_stream_tool_call(
    event: object,
    item: object,
    tool_call_id: str,
    tool_name: str,
    state: _ToolStreamState,
) -> None:
    state.names_by_id[tool_call_id] = tool_name
    for key in _stream_keys(event):
        state.ids_by_key[key] = tool_call_id
    for key in _stream_keys(item):
        state.ids_by_key[key] = tool_call_id


def _lookup_stream_tool_call_id(event: object, state: _ToolStreamState) -> str | None:
    for key in _stream_keys(event):
        tool_call_id = state.ids_by_key.get(key)
        if tool_call_id is not None:
            return tool_call_id
    return None


def _stream_keys(obj: object) -> list[str]:
    keys: list[str] = []
    for attr in ("item_id", "id"):
        value = getattr(obj, attr, None)
        if isinstance(value, str) and value:
            keys.append(f"{attr}:{value}")
    output_index = getattr(obj, "output_index", None)
    if isinstance(output_index, int):
        keys.append(f"output_index:{output_index}")
    return keys


def _stream_tool_call_id(item: object) -> str:
    return (
        getattr(item, "call_id", None) or getattr(item, "id", None) or f"call_{uuid.uuid4().hex}"
    )


def _function_call_to_tool_call(item: object) -> ToolCall:
    call_id = (
        getattr(item, "call_id", None) or getattr(item, "id", None) or f"call_{uuid.uuid4().hex}"
    )
    return ToolCall(
        id=call_id,
        function=ToolCallFunction(
            name=getattr(item, "name", "") or "",
            arguments=getattr(item, "arguments", "") or "",
        ),
    )


def _message_chars(message: Message) -> int:
    """Rough character count for token estimation. Tool-call args are
    serialized but image bytes / encrypted reasoning blobs aren't —
    those tend to dominate when present and would overshoot the
    estimate by 10x+ if naively counted."""
    total = 0
    content = message.content
    if isinstance(content, str):
        total += len(content)
    elif isinstance(content, list):
        for block in content:
            text = block.get("text") if isinstance(block, dict) else None
            if isinstance(text, str):
                total += len(text)
    for tool_call in message.tool_calls or []:
        total += len(tool_call.function.name) + len(tool_call.function.arguments)
    return total


def _parse_retry_after(exc: openai.RateLimitError) -> float | None:
    """Extract retry-after / retry-after-ms from the response."""
    response = getattr(exc, "response", None)
    if response is None:
        return None
    headers = getattr(response, "headers", None) or {}
    ms = headers.get("retry-after-ms") if hasattr(headers, "get") else None
    if ms is not None:
        try:
            return float(ms) / 1000.0
        except (TypeError, ValueError):
            pass
    secs = headers.get("retry-after") if hasattr(headers, "get") else None
    if secs is not None:
        try:
            return float(secs)
        except (TypeError, ValueError):
            pass
    return None


def _usage_int(usage: object, field: str) -> int | None:
    """Read one token count off a provider usage object.

    None when the provider did not report the field at all, so callers
    can tell "not reported" from a genuine zero.
    """
    value = getattr(usage, field, None)
    if value is None:
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


class _StalledCall:
    """Recover only one complete function call stalled on trailing whitespace."""

    def __init__(self) -> None:
        self.calls = 0
        self.index: int | None = None
        self.item_id: str | None = None
        self.call_id: str | None = None
        self.name: str | None = None
        self.arguments: list[str] = []
        self.whitespace = 0

    def open(self, item: object, index: int) -> None:
        self.calls += 1
        self.index = index
        self.item_id = getattr(item, "id", None)
        self.call_id = getattr(item, "call_id", None)
        self.name = getattr(item, "name", None)
        self.whitespace = 0
        self.arguments = [getattr(item, "arguments", "") or ""]

    def close(self, index: int) -> None:
        if self.index == index:
            self.index = None

    def feed(self, item_id: str, index: int, delta: str) -> ToolCall | None:
        if index != self.index or not item_id or item_id != self.item_id:
            self.index = None
        self.arguments.append(delta)
        self.whitespace = (
            self.whitespace + len(delta) if not delta.strip() else len(delta) - len(delta.rstrip())
        )
        if self.whitespace < 300:
            return None
        if self.calls == 1 and self.index is not None and self.call_id and self.name:
            body = "".join(self.arguments).rstrip(" \r\n\t")
            try:
                parse_arguments(body)
            except ValueError:
                pass
            else:
                return ToolCall(self.call_id, ToolCallFunction(self.name, body))
        raise StreamInterrupted(
            "tool arguments contain 300 consecutive whitespace characters", retryable=True
        )
