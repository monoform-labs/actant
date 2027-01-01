"""One contract for every model an agent may run on, at the provider's HTTP boundary.

Each fake server refuses what the real one documents refusing, so a request that would be a
400 in production is one here. A behaviour a provider cannot do fails; none is skipped."""

from __future__ import annotations

import base64
import hashlib
import json
from collections.abc import Callable
from typing import Any, Protocol, cast, get_args

import anthropic
import httpx
import openai
import pytest
from google import genai  # pyright: ignore[reportAttributeAccessIssue]
from google.genai import types

from actant.agents import AgentDefinition
from actant.infra.blocks import Base64Source, InlineImageBlock, TextBlock, UrlImageBlock
from actant.llm import Message, ThinkingLevel
from actant.llm.base import LLMClient
from actant.llm.errors import StreamInterrupted
from actant.llm.providers.anthropic import AnthropicProvider
from actant.llm.providers.gemini import GeminiProvider
from actant.llm.providers.openai import OpenAIProvider
from actant.runtime.events.streaming import StreamListener
from actant.runtime.session import message_to_parts, parts_to_messages
from actant.runtime.temporal.activities.runs import _tool_records
from actant.runtime.temporal.types import RunTurnInput

from actant.tools import ToolRegistry, tool
from actant.tools.calls import ToolCallStatus

Body = dict[str, Any]
Call = tuple[str, str, Body]
PNG = InlineImageBlock(source=Base64Source(media_type="image/png", data="iVBORw0KGgo="))
PHOTO = UrlImageBlock(url="https://files.test/b.jpg?sig=1", media_type="image/jpeg")
LOOK: Call = ("call_look", "look", {"at": "door"})
SAVE: Call = ("call_save", "save", {})


def _sse(events: list[Body], named: bool = True) -> httpx.Response:
    lines = [
        (f"event: {event['type']}\n" if named else "") + f"data: {json.dumps(event)}\n\n"
        for event in events
    ]
    return httpx.Response(200, headers={"content-type": "text/event-stream"}, text="".join(lines))


def _digest(value: object) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


class Server(Protocol):
    """One provider's API: its answers, its refusals, and where its requests keep things."""

    model: str
    levels: tuple[ThinkingLevel, ...]
    #: The model's own thinking in its last answer, which it must get back unchanged.
    sealed: str

    def client(self, http: httpx.AsyncClient, level: ThinkingLevel) -> LLMClient: ...
    def refusal(self, request: httpx.Request, body: Body) -> str | None: ...

    #: What the server says of an answer that was refused, ran out of length, or was filtered.
    endings: dict[str, str]

    def answer(self, body: Body, calls: list[Call], ending: str) -> httpx.Response: ...
    def level(self, body: Body) -> str: ...
    def tools(self, body: Body) -> list[str]: ...
    def results(self, body: Body) -> dict[str, list[str]]:
        """Each call's answer: its text, then the address or data of each picture in it."""
        ...


def _claude_part(part: Body) -> str:
    if part["type"] == "text":
        return part["text"]
    return part["source"].get("url") or part["source"]["data"]


class Claude:
    model = "claude-opus-5-6"
    # Claude's filter is its refusal.
    endings = {"refused": "refusal", "length": "max_tokens", "filtered": "refusal"}
    levels = get_args(ThinkingLevel)

    def client(self, http: httpx.AsyncClient, level: ThinkingLevel) -> LLMClient:
        sdk = anthropic.AsyncAnthropic(api_key="test", http_client=http)
        return AnthropicProvider(self.model, client=sdk, thinking_level=level)

    def refusal(self, request: httpx.Request, body: Body) -> str | None:
        if "tool_choice" in body:
            return "tool_choice cannot force a tool on this model"
        drops = (
            body["thinking"].get("block_binding") == {"prefix_mismatch_behavior": "drop_block"}
            and "thinking-binding-controls-2026-08-01" in request.headers["anthropic-beta"]
        )
        for index, message in enumerate(body["messages"]):
            for block in message["content"] if message["role"] == "assistant" else []:
                changed = block.get("signature") not in (None, _digest(body["messages"][:index]))
                if changed and not drops:
                    return "thinking block does not match the messages before it"
        return None

    def answer(self, body: Body, calls: list[Call], ending: str) -> httpx.Response:
        stop_reason = self.endings.get(ending, "end_turn")
        self.sealed = _digest(body["messages"])
        blocks: list[Body] = [{"type": "thinking", "thinking": "", "signature": ""}]
        deltas = [[{"type": "signature_delta", "signature": self.sealed}]]
        for call_id, name, args in calls:
            blocks.append({"type": "tool_use", "id": call_id, "name": name, "input": {}})
            deltas.append([{"type": "input_json_delta", "partial_json": json.dumps(args)}])
        blocks.append({"type": "text", "text": ""})
        deltas.append([{"type": "text_delta", "text": "hello"}])
        if stop_reason == "refusal":  # comes with no content at all
            blocks.clear()
        usage = {
            "input_tokens": 400,
            "cache_read_input_tokens": 600,
            "cache_creation_input_tokens": 0,
            "output_tokens": 1,
        }
        start = {
            "id": "answer_1",
            "type": "message",
            "role": "assistant",
            "model": self.model,
            "content": [],
            "stop_reason": None,
            "stop_sequence": None,
            "usage": usage,
        }
        events: list[Body] = [{"type": "message_start", "message": start}]
        for index, block in enumerate(blocks):
            events.append({"type": "content_block_start", "index": index, "content_block": block})
            for delta in deltas[index]:
                events.append({"type": "content_block_delta", "index": index, "delta": delta})
            events.append({"type": "content_block_stop", "index": index})
        stop = {"stop_reason": stop_reason, "stop_sequence": None}
        events.append({"type": "message_delta", "delta": stop, "usage": {"output_tokens": 50}})
        events.append({"type": "message_stop"})
        return _sse(events)

    def level(self, body: Body) -> str:
        return body["output_config"]["effort"]

    def tools(self, body: Body) -> list[str]:
        return [tool["name"] for tool in body["tools"]]

    def results(self, body: Body) -> dict[str, list[str]]:
        found: dict[str, list[str]] = {}
        for message in body["messages"]:
            for block in message["content"] if isinstance(message["content"], list) else []:
                if block["type"] == "tool_result":
                    content = block["content"]
                    if isinstance(content, str):
                        content = [{"type": "text", "text": content}]
                    found[block["tool_use_id"]] = [_claude_part(part) for part in content]
        return found


class GPT:
    model = "gpt-6.3-astra"
    sealed = "sealed"
    endings = {"refused": "refusal", "length": "max_output_tokens", "filtered": "content_filter"}
    levels = get_args(ThinkingLevel)

    def client(self, http: httpx.AsyncClient, level: ThinkingLevel) -> LLMClient:
        sdk = openai.AsyncOpenAI(api_key="test", http_client=http)
        return OpenAIProvider(self.model, client=sdk, thinking_level=level)

    def refusal(self, request: httpx.Request, body: Body) -> str | None:
        if "instructions" in body:
            return "instructions are never cached: send a leading developer message"
        if body["input"][0]["role"] != "developer":
            return "the system prompt is missing"
        asked = [item["call_id"] for item in body["input"] if item["type"] == "function_call"]
        return None if asked == list(self.results(body)) else "a call has no output"

    def answer(self, body: Body, calls: list[Call], ending: str) -> httpx.Response:
        output: list[Body] = [
            {"type": "reasoning", "id": "rs_1", "summary": [], "encrypted_content": self.sealed}
        ]
        for call_id, name, args in calls:
            item = {"type": "function_call", "id": f"fc_{call_id}", "call_id": call_id}
            output.append({**item, "name": name, "arguments": json.dumps(args)})
        text = {"type": "output_text", "text": "hello", "annotations": []}
        said = {"type": "message", "id": "msg_1", "role": "assistant", "status": "completed"}
        refusal = {"type": "refusal", "refusal": "I cannot help with that."}
        output.append({**said, "content": [refusal if ending == "refused" else text]})
        response = {
            "id": "answer_1",
            "object": "response",
            "created_at": 0,
            "model": self.model,
            "status": "completed",
            "output": output,
            "parallel_tool_calls": True,
            "tool_choice": "auto",
            "tools": [],
            "usage": {
                "input_tokens": 1000,
                "input_tokens_details": {"cached_tokens": 600},
                "output_tokens": 50,
                "output_tokens_details": {"reasoning_tokens": 20},
                "total_tokens": 1050,
            },
        }
        opening = {**response, "status": "in_progress", "output": [], "usage": None}
        events: list[Body] = [{"type": "response.created", "response": opening}]
        for index, item in enumerate(output):
            at = {"output_index": index, "item_id": item["id"]}
            empty = {"arguments": ""} if item["type"] == "function_call" else {}
            empty = {"content": []} if item["type"] == "message" else empty
            added = {"type": "response.output_item.added", "output_index": index}
            events.append({**added, "item": {**item, **empty}})
            if item["type"] == "function_call":
                name = "response.function_call_arguments"
                events.append({"type": f"{name}.delta", **at, "delta": item["arguments"]})
                whole = {"arguments": item["arguments"], "name": item["name"]}
                events.append({"type": f"{name}.done", **at, **whole})
            if item["type"] == "message":
                at["content_index"] = 0
                part = {**text, "text": ""}
                events.append({"type": "response.content_part.added", **at, "part": part})
                delta = {"delta": "hello", "logprobs": []}
                events.append({"type": "response.output_text.delta", **at, **delta})
            done = {"type": "response.output_item.done", "output_index": index}
            events.append({**done, "item": item})
        if ending in ("length", "filtered"):
            cut = {"status": "incomplete", "incomplete_details": {"reason": self.endings[ending]}}
            events.append({"type": "response.incomplete", "response": {**response, **cut}})
        else:
            events.append({"type": "response.completed", "response": response})
        return _sse([{"sequence_number": n, **event} for n, event in enumerate(events)])

    def level(self, body: Body) -> str:
        return body["reasoning"]["effort"]

    def tools(self, body: Body) -> list[str]:
        return [tool["name"] for tool in body["tools"]]

    def results(self, body: Body) -> dict[str, list[str]]:
        found: dict[str, list[str]] = {}
        for item in body["input"]:
            if item["type"] == "function_call_output":
                output = item["output"]
                parts = (
                    [{"type": "input_text", "text": output}] if isinstance(output, str) else output
                )
                found[item["call_id"]] = [
                    part["text"]
                    if part["type"] == "input_text"
                    else part["image_url"].removeprefix("data:image/png;base64,")
                    for part in parts
                ]
        return found


def _field(body: Body, name: str) -> Any:
    """Google's JSON takes a field in either spelling, and its SDK sends both."""
    first, *rest = name.split("_")
    return body.get(name) or body.get(first + "".join(word.title() for word in rest))


class Gemini:
    model = "gemini-4-neon"
    levels = ("low", "medium", "high", "xhigh")
    sealed = base64.b64encode(b"signed").decode()
    endings = {"refused": "SAFETY", "length": "MAX_TOKENS", "filtered": "PROHIBITED_CONTENT"}

    def client(self, http: httpx.AsyncClient, level: ThinkingLevel) -> LLMClient:
        options = types.HttpOptions(httpx_async_client=http)
        sdk = genai.Client(api_key="test", http_options=options)
        return GeminiProvider(self.model, client=sdk, thinking_level=level)

    def refusal(self, request: httpx.Request, body: Body) -> str | None:
        contents = body["contents"]
        for index, content in enumerate(contents):
            asked = [part for part in content["parts"] if "functionCall" in part]
            if not asked:
                continue
            if "thoughtSignature" not in asked[0]:
                return "function call is missing a thought_signature"
            answers = contents[index + 1]["parts"]
            ids = [part["functionResponse"]["id"] for part in answers]
            if ids != [part["functionCall"]["id"] for part in asked]:
                return "the next content must answer every call of this step"
        return None

    def answer(self, body: Body, calls: list[Call], ending: str) -> httpx.Response:
        parts: list[Body] = [
            {"functionCall": {"id": call_id, "name": name, "args": args}}
            for call_id, name, args in calls
        ]
        parts.append({"text": "hello"})
        parts[0]["thoughtSignature"] = self.sealed
        usage = {
            "promptTokenCount": 1000,
            "cachedContentTokenCount": 600,
            "candidatesTokenCount": 30,
            "thoughtsTokenCount": 20,
            "totalTokenCount": 1050,
        }
        chunks: list[Body] = [
            {"candidates": [{"content": {"role": "model", "parts": [part]}}]} for part in parts
        ]
        chunks[-1]["candidates"][0]["finishReason"] = self.endings.get(ending, "STOP")
        if ending == "filtered":  # the prompt is blocked, and nothing is answered
            chunks = [{"promptFeedback": {"blockReason": self.endings[ending]}}]
        return _sse(
            [{**chunk, "responseId": "answer_1", "usageMetadata": usage} for chunk in chunks],
            named=False,
        )

    def level(self, body: Body) -> str:
        return _field(body["generationConfig"]["thinkingConfig"], "thinking_level").lower()

    def tools(self, body: Body) -> list[str]:
        return [tool["name"] for tool in body["tools"][0]["functionDeclarations"]]

    def results(self, body: Body) -> dict[str, list[str]]:
        found: dict[str, list[str]] = {}
        for content in body["contents"]:
            for part in content["parts"]:
                if answer := part.get("functionResponse"):
                    found[answer["id"]] = [answer["response"]["output"]] + [
                        _field(file, "file_uri")
                        if (file := _field(picture, "file_data"))
                        else _field(picture, "inline_data")["data"]
                        for picture in answer.get("parts", [])
                    ]
        return found


class Session:
    """A model client whose requests reach ``server``, and what was sent."""

    def __init__(self, server: Server, level: ThinkingLevel = "medium") -> None:
        self.server = server
        self.sent: list[Body] = []
        self.calls: list[Call] = []
        self.failures: list[httpx.Response] = []
        self.ending = "whole"
        http = httpx.AsyncClient(transport=httpx.MockTransport(self._handle))
        self.llm = server.client(http, level)

    def _handle(self, request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        self.sent.append(body)
        if self.failures:
            return self.failures.pop(0)
        if problem := self.server.refusal(request, body):
            return httpx.Response(400, json={"error": {"message": problem, "code": 400}})
        return self.server.answer(body, self.calls, self.ending)

    async def ask(self, messages: list[Message], **options: Any) -> Message:
        """The answer as the next turn reads it: stored, and read back."""
        answer = await self.llm.complete("Be brief.", messages, TOOLS, **options)
        [stored] = parts_to_messages(message_to_parts(answer))
        return stored


@tool
async def look(at: str) -> str:
    """Look."""
    return at


@tool
async def save() -> str:
    """Save."""
    return "saved"


REGISTRY = ToolRegistry([look, save])
TOOLS = REGISTRY.schemas_for()


def _result(call: Call, *blocks: TextBlock | InlineImageBlock | UrlImageBlock) -> Message:
    return Message(role="tool", tool_call_id=call[0], name=call[1], content=list(blocks))


SERVERS = cast(list[Callable[[], Server]], [Claude, GPT, Gemini])


@pytest.fixture(params=SERVERS)
def server(request: pytest.FixtureRequest) -> Server:
    return request.param()


async def test_a_dropped_picture_leaves_the_rest_of_the_history_usable(server: Server) -> None:
    session = Session(server)
    session.calls = [LOOK]
    seen = Message(role="user", content=[TextBlock(text="this one"), PNG])
    answer = await session.ask([seen])
    sealed = server.sealed
    dropped = Message(role="user", content=[TextBlock(text="this one"), TextBlock(text="gone")])
    done = await session.ask([dropped, answer, _result(LOOK, TextBlock(text="a door"))])
    assert done.content == "hello"
    assert PNG.source.data in json.dumps(session.sent[0])
    assert PNG.source.data not in json.dumps(session.sent[1])
    assert sealed in json.dumps(session.sent[1])


async def test_a_last_turn_keeps_every_tool_and_refuses_the_rest(server: Server) -> None:
    session = Session(server)
    session.calls = [LOOK, SAVE]
    agent = AgentDefinition(
        id="a", name="a", persona="p", llm=session.llm, tools=REGISTRY, final_tools=("save",)
    )
    hello = [Message(role="user", content="go")]
    answer = await agent.complete(hello, None, only=agent.final_tools)
    await agent.complete(hello, None)
    last, usual = session.sent
    # the cached prefix holds, and the model is told
    assert server.tools(last) == server.tools(usual) == ["look", "save"]
    assert "call only save" in json.dumps(last) and "call only" not in json.dumps(usual)
    turn = RunTurnInput(agent_id="a", thread_id="t", run_id="r", turn_id="u", turn_index=1)
    refused, allowed = _tool_records(turn, answer, agent.final_tools)
    assert refused.status is ToolCallStatus.BLOCKED and "only save" in str(refused.result)
    assert allowed.status is not ToolCallStatus.BLOCKED and allowed.result is None


@pytest.mark.parametrize("level", get_args(ThinkingLevel))
async def test_a_thinking_level_is_sent_or_refused_when_made(
    server: Server, level: ThinkingLevel
) -> None:
    if level not in server.levels:
        with pytest.raises(ValueError, match=level):
            Session(server, level)
        return
    session = Session(server, level)
    await session.ask([Message(role="user", content="go")])
    assert server.level(session.sent[0]) == level


async def test_parallel_calls_stream_and_their_answers_go_back_together(server: Server) -> None:
    session = Session(server)
    session.calls = [LOOK, SAVE]
    events: list[tuple[str, str]] = []

    class Listener(StreamListener):
        async def on_tool_call_start(self, tool_call_id: str, name: str) -> None:
            events.append((tool_call_id, name))

        async def on_tool_call_args_delta(self, tool_call_id: str, delta: str) -> None:
            events.append((tool_call_id, delta))

        async def on_tool_call_args_complete(self, tool_call_id: str) -> None:
            events.append((tool_call_id, "complete"))

    hello = Message(role="user", content="go")
    answer = await session.ask([hello], listener=Listener())
    assert events == [
        (call_id, said)
        for call_id, name, args in (LOOK, SAVE)
        for said in (name, json.dumps(args), "complete")
    ]
    assert [(call.id, call.function.name) for call in answer.tool_calls or []] == [
        LOOK[:2],
        SAVE[:2],
    ]
    results = [_result(LOOK, TextBlock(text="a door")), _result(SAVE, TextBlock(text="saved"))]
    assert (await session.ask([hello, answer, *results])).content == "hello"
    assert server.results(session.sent[1]) == {"call_look": ["a door"], "call_save": ["saved"]}


async def test_pictures_in_a_tool_result_stay_in_that_result(server: Server) -> None:
    session = Session(server)
    session.calls = [LOOK, SAVE]
    hello = Message(role="user", content="go")
    answer = await session.ask([hello])
    shown = _result(LOOK, TextBlock(text="two views"), PNG, PHOTO)
    await session.ask([hello, answer, shown, _result(SAVE, TextBlock(text="saved"))])
    assert server.results(session.sent[1]) == {
        "call_look": ["two views", PNG.source.data, PHOTO.url],
        "call_save": ["saved"],
    }


async def test_usage_counts_cached_input_and_all_output(server: Server) -> None:
    session = Session(server)
    reports: list[tuple[str, str, Any]] = []

    class Listener(StreamListener):
        async def on_usage(self, response_id: str, model: str, usage: Any, status: str) -> None:
            reports.append((response_id, model, usage))

    answer = await session.llm.complete(
        "S", [Message(role="user", content="go")], [], listener=Listener()
    )
    assert (answer.input_tokens, answer.cache_read_tokens, answer.output_tokens) == (1000, 600, 50)
    [(response_id, model, usage)] = reports
    assert (response_id, model) == ("answer_1", server.model)
    assert usage["input_tokens"] == 1000 and usage["output_tokens"] == 50
    assert usage["input_tokens_details"]["cached_tokens"] == 600
    assert usage["total_tokens"] == 1050


@pytest.mark.parametrize("status", [429, 503])
async def test_a_busy_server_is_asked_again(server: Server, status: int) -> None:
    session = Session(server)
    session.failures = [
        httpx.Response(status, headers={"retry-after-ms": "1"}, json={"error": {"code": status}})
    ]
    assert (await session.ask([Message(role="user", content="go")])).content == "hello"
    assert len(session.sent) == 2


@pytest.mark.parametrize("ending", ["refused", "length", "filtered"])
async def test_an_unfinished_answer_raises_its_reason_and_is_not_asked_again(
    server: Server, ending: str
) -> None:
    session = Session(server)
    session.ending = ending
    with pytest.raises(StreamInterrupted, match=server.endings[ending]) as raised:
        await session.ask([Message(role="user", content="go")])
    assert not raised.value.retryable and len(session.sent) == 1


async def test_a_thread_begun_on_another_model_goes_on(server: Server) -> None:
    hello = Message(role="user", content="go")
    for other in SERVERS:
        before = Session(other())
        before.calls = [LOOK, SAVE]
        answer = await before.ask([hello])
        results = [_result(call, TextBlock(text="ok")) for call in (LOOK, SAVE)]
        session = Session(server)
        assert (await session.ask([hello, answer, *results])).content == "hello"


def test_what_a_request_may_carry_is_declared(server: Server) -> None:
    llm = Session(server).llm
    assert (llm.context_window_tokens, llm.max_images_per_request) == {
        "claude-opus-5-6": (1_000_000, 600),
        "gpt-6.3-astra": (922_000, 1_500),
        "gemini-4-neon": (1_048_576, 3_600),
    }[server.model]
