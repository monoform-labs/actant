"""Gemini adapter, over generateContent."""

from __future__ import annotations

import base64
import json
import uuid
from collections.abc import Sequence
from typing import TYPE_CHECKING

from google import genai  # pyright: ignore[reportAttributeAccessIssue]
from google.genai import types

from actant.core import JSONObject
from actant.infra.blocks import AssetBlock, CompactionBlock, PromptBlock, TextBlock, UrlImageBlock
from actant.llm.arguments import encode_arguments
from actant.llm.base import EditFormat, ThinkingLevel
from actant.llm.errors import StreamCancelled, StreamInterrupted
from actant.llm.messages import Message, ToolCall, ToolCallFunction
from actant.llm.providers._shared import (
    checked_thinking,
    env_api_key,
    sanitize_tool_messages,
    unresolved,
)

if TYPE_CHECKING:
    from actant.runtime.events.streaming import StreamListener

_TO_HIGH: tuple[ThinkingLevel, ...] = ("low", "medium", "high")
_TO_XHIGH: tuple[ThinkingLevel, ...] = (*_TO_HIGH, "xhigh")
#: The released models with no shutdown date, and the levels each takes (none takes ``max``):
#: https://aistudio.google.com/docs/models and https://aistudio.google.com/docs/thinking
GEMINI_MODELS: dict[str, tuple[ThinkingLevel, ...]] = {
    "gemini-4-carbon": _TO_HIGH,
    "gemini-4-neon": _TO_XHIGH,
    "gemini-4-hydrogen": _TO_XHIGH,
    "gemini-helium": _TO_XHIGH,
    "gemini-3.8-flash": _TO_HIGH,
    "gemini-3.6-flash": _TO_HIGH,
    "gemini-3.5-flash-lite": _TO_HIGH,
}
#: Google's stand-in for the signature a call must carry, for calls Gemini did not make.
_UNSIGNED = b"skip_thought_signature_validator"


class GeminiProvider:
    """LLMClient implementation for the current Gemini models."""

    # Gemini CLI's own edit tool is find and replace
    edit_format: EditFormat = "edit_files"

    def __init__(
        self,
        model_id: str,
        *,
        api_key: str | None = None,
        thinking_level: ThinkingLevel = "medium",
        client: genai.Client | None = None,
    ) -> None:
        self.model_id = model_id.removeprefix("gemini/")
        if self.model_id not in GEMINI_MODELS:
            raise ValueError(
                f"{model_id} is not a supported Gemini model: use one of {list(GEMINI_MODELS)}"
            )
        self.thinking_level: ThinkingLevel = checked_thinking(
            model_id, thinking_level, GEMINI_MODELS[self.model_id]
        )
        self.context_window_tokens: int | None = 1_048_576
        self.max_images_per_request: int | None = 3_600
        self.client = client or genai.Client(api_key=env_api_key("GEMINI_API_KEY", api_key))

    @staticmethod
    def convert_tools(tools: list[dict]) -> list[types.FunctionDeclaration]:
        return [
            types.FunctionDeclaration(
                name=tool["function"]["name"],
                description=tool["function"].get("description", ""),
                parameters_json_schema=tool["function"].get("parameters"),
            )
            for tool in tools
        ]

    @staticmethod
    def convert_messages(messages: Sequence[Message]) -> list[types.Content]:
        contents: list[types.Content] = []
        answering = False
        for message in messages:
            if message.role == "tool":
                # One step's results go in one content: split up, the API refuses them.
                if not answering:
                    contents.append(types.Content(role="user", parts=[]))
                contents[-1].parts = [*(contents[-1].parts or []), _tool_result(message)]
            elif message.role == "assistant":
                contents.append(types.Content(role="model", parts=_assistant_parts(message)))
            else:
                contents.append(types.Content(role="user", parts=_parts(message.content)))
            answering = message.role == "tool"
        return contents

    def _config(
        self,
        system: str,
        tools: list[dict],
        allowed_tools: tuple[str, ...],
        max_output_tokens: int | None,
    ) -> types.GenerateContentConfig:
        config = types.GenerateContentConfig(
            system_instruction=system or None,
            max_output_tokens=max_output_tokens,
            thinking_config=types.ThinkingConfig(
                include_thoughts=True, thinking_level=types.ThinkingLevel(self.thinking_level)
            ),
            # The SDK retries only when asked to.
            http_options=types.HttpOptions(retry_options=types.HttpRetryOptions()),
        )
        if tools:
            config.tools = [types.Tool(function_declarations=self.convert_tools(tools))]
        if allowed_tools:
            config.tool_config = types.ToolConfig(
                function_calling_config=types.FunctionCallingConfig(
                    mode=types.FunctionCallingConfigMode.ANY,
                    allowed_function_names=list(allowed_tools),
                )
            )
        return config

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
        stream = await self.client.aio.models.generate_content_stream(
            model=self.model_id,
            contents=self.convert_messages(sanitize_tool_messages(messages)),
            config=self._config(system, tools, allowed_tools, max_output_tokens),
        )
        parts: list[types.Part] = []
        response_id = ""
        finished: types.FinishReason | types.BlockedReason | None = None
        usage: types.GenerateContentResponseUsageMetadata | None = None
        async for chunk in stream:
            if listener is not None and listener.cancel_requested():
                raise StreamCancelled
            response_id = chunk.response_id or response_id
            usage = chunk.usage_metadata or usage  # each chunk's counts include the last's
            if chunk.prompt_feedback is not None:  # the prompt itself was refused
                finished = chunk.prompt_feedback.block_reason or finished
            for candidate in chunk.candidates or []:
                finished = candidate.finish_reason or finished
                for part in (candidate.content and candidate.content.parts) or []:
                    if part.function_call is not None and not part.function_call.id:
                        part.function_call.id = f"call_{uuid.uuid4().hex}"
                    parts.append(part)
                    if listener is not None:
                        await _forward(part, listener)
        reason = finished.value if finished is not None else "the stream closed"
        if listener is not None and usage is not None:
            await listener.on_usage(response_id, self.model_id, _usage_report(usage), reason)
        if finished != types.FinishReason.STOP:
            raise StreamInterrupted(
                f"the model did not finish its answer: {reason}",
                retryable=finished is None,
                tokens=usage.total_token_count if usage is not None else None,
            )
        answer = _message(parts)
        if usage is not None:
            answer.input_tokens = usage.prompt_token_count
            answer.output_tokens = _output_tokens(usage)
            answer.cache_read_tokens = usage.cached_content_token_count or 0  # 0 is left out
        return answer


async def _forward(part: types.Part, listener: "StreamListener") -> None:
    if part.text:
        if part.thought:
            await listener.on_thinking_delta(part.text)
        else:
            await listener.on_text_delta(part.text)
    if part.function_call is not None:
        # Gemini sends a call whole.
        call = _tool_call(part.function_call)
        await listener.on_tool_call_start(call.id, call.function.name)
        await listener.on_tool_call_args_delta(call.id, call.function.arguments)
        await listener.on_tool_call_args_complete(call.id)


def _message(parts: list[types.Part]) -> Message:
    calls = [_tool_call(part.function_call) for part in parts if part.function_call is not None]
    return Message(
        role="assistant",
        content="".join(part.text or "" for part in parts if not part.thought) or None,
        tool_calls=calls or None,
        thought_summary="".join(part.text or "" for part in parts if part.thought) or None,
        reasoning_items=[part.model_dump(mode="json", exclude_none=True) for part in parts]
        or None,
    )


def _tool_call(call: types.FunctionCall) -> ToolCall:
    return ToolCall(
        id=call.id or "",
        function=ToolCallFunction(name=call.name or "", arguments=encode_arguments(call.args)),
    )


def _output_tokens(usage: types.GenerateContentResponseUsageMetadata) -> int:
    return (usage.candidates_token_count or 0) + (usage.thoughts_token_count or 0)


def _usage_report(usage: types.GenerateContentResponseUsageMetadata) -> JSONObject:
    """Usage in the OpenAI Responses shape (input includes cache, output includes thinking)."""
    return {
        "input_tokens": usage.prompt_token_count or 0,
        "input_tokens_details": {"cached_tokens": usage.cached_content_token_count or 0},
        "output_tokens": _output_tokens(usage),
        "total_tokens": usage.total_token_count or 0,
    }


def _assistant_parts(message: Message) -> list[types.Part]:
    items = message.reasoning_items or []
    if items and all(isinstance(item, dict) and "type" not in item for item in items):
        # Sent back exactly as returned: a signature belongs to the part it came on.
        # Another provider's items name a type; these do not.
        return [types.Part.model_validate_json(json.dumps(item)) for item in items]
    parts = _parts(message.content) if message.content or not message.tool_calls else []
    for index, call in enumerate(message.tool_calls or []):
        parts.append(
            types.Part(
                function_call=types.FunctionCall(
                    id=call.id,
                    name=call.function.name,
                    args=json.loads(call.function.arguments or "{}"),
                ),
                thought_signature=_UNSIGNED if index == 0 else None,
            )
        )
    return parts


def _parts(content: str | list[PromptBlock] | None) -> list[types.Part]:
    if not isinstance(content, list):
        return [types.Part(text=content or "")]
    parts: list[types.Part] = []
    for block in content:
        if isinstance(block, TextBlock):
            parts.append(types.Part(text=block.text))
        elif isinstance(block, UrlImageBlock):
            file = types.FileData(file_uri=block.url, mime_type=block.media_type)
            parts.append(types.Part(file_data=file))
        elif isinstance(block, AssetBlock | CompactionBlock):
            unresolved(block)
        else:
            data = base64.b64decode(block.source.data)
            blob = types.Blob(mime_type=block.source.media_type, data=data)
            parts.append(types.Part(inline_data=blob))
    return parts


def _tool_result(message: Message) -> types.Part:
    texts: list[str] = []
    images: list[types.FunctionResponsePart] = []
    for part in _parts(message.content):
        if part.inline_data is not None:
            blob = types.FunctionResponseBlob(
                mime_type=part.inline_data.mime_type, data=part.inline_data.data
            )
            images.append(types.FunctionResponsePart(inline_data=blob))
        elif part.file_data is not None:
            file = types.FunctionResponseFileData(
                file_uri=part.file_data.file_uri, mime_type=part.file_data.mime_type
            )
            images.append(types.FunctionResponsePart(file_data=file))
        else:
            texts.append(part.text or "")
    return types.Part(
        function_response=types.FunctionResponse(
            id=message.tool_call_id,
            name=message.name,
            response={"output": "\n".join(texts)},
            parts=images or None,
        )
    )
