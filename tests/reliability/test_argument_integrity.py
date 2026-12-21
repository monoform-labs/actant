"""A missing or damaged argument object cannot invoke a tool with its defaults."""

from dataclasses import replace

import pytest
from test_workflow_thread import _tool_call
from worker_fixtures import context

from actant import tool
from actant.llm.providers.fake import FakeLLM, FakeResponse
from actant.runtime.local import LocalThreadRuntime
from actant.runtime.temporal.types import ThreadInput


@pytest.mark.parametrize(
    "raw",
    [
        "",
        " ",
        "[1]",
        "null",
        "true",
        "4",
        '"text"',
        "{",
        '{"action":"secret"',
        '{"action":"first","action":"other"}',
        '{"nested":{"x":1,"x":2}}',
        '{"action":NaN}',
        '{"action":Infinity}',
        '{"action":1e999}',
        '{"action":"\\u0000"}',
        '{"action":"\\udabc"}',
    ],
)
async def test_ambiguous_argument_objects_reject_the_entire_group(stores, raw):
    seen = []

    @tool
    async def place(action: str = "default") -> str:
        """Run the requested action."""
        seen.append(action)
        return action

    first = _tool_call("place", '{"action":"valid"}')
    second = _tool_call("place", raw)
    model = FakeLLM([FakeResponse(tool_calls=[first, second])])
    runtime = LocalThreadRuntime(context(stores, model, [place]))
    result = await runtime.run(ThreadInput("a", "t", 1))
    assert not seen
    assert result.outcome == "failed" and result.turn_count == 0
    assert (
        result.stop_reason
        and "argument" in result.stop_reason
        and "secret" not in result.stop_reason
    )
    assert not await stores.messages.list_for_thread("a", "t")
    for call in [first, second]:
        with pytest.raises(KeyError):
            await stores.tool_calls.get(call.id)


@pytest.mark.parametrize("change", ["blank_name", "nul_name", "type", "nul_id", "valid"])
async def test_only_a_function_with_an_explicit_object_can_use_defaults(stores, change):
    seen = []

    @tool
    async def place(action: str = "default") -> str:
        """Run the requested action."""
        seen.append(action)
        return action

    call = _tool_call("place", " { } ")
    if change in {"blank_name", "nul_name"}:
        call.function.name = " " if change == "blank_name" else "p\0ace"
    if change == "type":
        call = replace(call, type="future")
    if change == "nul_id":
        call = replace(call, id="call\0bad")
    model = FakeLLM([FakeResponse(tool_calls=[call])])
    result = await LocalThreadRuntime(context(stores, model, [place])).run(
        ThreadInput("a", "t", 1)
    )
    assert seen == (["default"] if change == "valid" else [])
    assert result.outcome == ("exhausted" if change == "valid" else "failed")
