"""Typed provider results must not turn a damaged object into default arguments."""

import pytest
from anthropic.types import ToolUseBlock
from google.genai import types

from actant.llm.messages import Message
from actant.llm.providers.anthropic import _tool_call_from_block
from actant.llm.providers.gemini import _tool_call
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
def test_structured_adapter_requires_a_json_object(provider: str, data: object) -> None:
    def read():
        if provider == "anthropic":
            return _tool_call_from_block(
                ToolUseBlock.model_construct(type="tool_use", id="call", name="place", input=data)
            )
        return _tool_call(types.FunctionCall.model_construct(id="call", name="place", args=data))

    if data in ({}, {"action": "go"}):
        [part] = message_to_parts(Message(role="assistant", tool_calls=[read()]))
        assert part.args == data
    else:
        with pytest.raises(ValueError, match="argument"):
            read()
