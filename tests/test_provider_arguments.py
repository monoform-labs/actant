"""Typed provider results must not turn a damaged object into default arguments."""

from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
from test_workflow_thread import _tool_call

from actant.llm.messages import Message
from actant.llm.providers.anthropic import _tool_call_from_block
from actant.llm.providers.gemini import GeminiProvider
from actant.runtime.session import message_to_parts


@pytest.mark.parametrize("provider", ["anthropic", "gemini"])
@pytest.mark.parametrize(
    "data",
    [
        None,
        False,
        "",
        0,
        [],
        [1],
        {"a": object()},
        {"a": float("nan")},
        {"a": {1: "x"}},
        {},
        {"action": "go"},
    ],
)
async def test_structured_adapter_requires_a_json_object(provider, data):
    async def complete():
        block = SimpleNamespace(name="place", id="call", input=data, args=data)
        if provider == "anthropic":
            return [_tool_call_from_block(block)]

        async def stream():
            part = SimpleNamespace(function_call=block)
            content = SimpleNamespace(parts=[part])
            yield SimpleNamespace(candidates=[SimpleNamespace(content=content)])

        client = Mock()
        client.aio.models.generate_content_stream = AsyncMock(return_value=stream())
        adapter = GeminiProvider("test", client=client, check_thinking_support=False)
        return (await adapter.complete("", [], [])).tool_calls

    if data in ({}, {"action": "go"}):
        calls = await complete()
        assert (
            calls and message_to_parts(Message(role="assistant", tool_calls=calls))[0].args == data
        )
    else:
        with pytest.raises(ValueError, match="argument"):
            await complete()


@pytest.mark.parametrize("damaged", ["", '{"x":1,"x":2}', "false", "[1]", '{"x":1e999}'])
def test_parts_cannot_make_an_uncertain_argument_list_look_valid(damaged):
    with pytest.raises(ValueError, match="argument"):
        message_to_parts(Message(role="assistant", tool_calls=[_tool_call("place", damaged)]))
