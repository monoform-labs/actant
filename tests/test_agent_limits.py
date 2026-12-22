"""What an agent definition and a person allow holds, whatever the model or a payload says."""

from __future__ import annotations

from dataclasses import replace

import pytest

from actant import tool
from actant.agents import AgentDefinition
from actant.llm.messages import Message, ToolCall, ToolCallFunction
from actant.llm.providers.fake import FakeLLM, FakeResponse
from actant.runtime.temporal.activities.context import ActivityContext
from actant.runtime.temporal.types import ThreadInput
from actant.tools import ToolRegistry
from actant.tools.admission import ToolResolution
from actant.tools.calls import ToolCallStatus
from runtime_fixtures import Host, static_agents

ran: list[str] = []


@tool
async def look(text: str = "") -> str:
    """Look."""
    ran.append(f"look {text}")
    return "seen"


@tool
async def delete() -> str:
    """Delete everything."""
    ran.append("delete")
    return "deleted"


def _call(id: str, name: str, arguments: str = "{}") -> ToolCall:
    return ToolCall(id=id, function=ToolCallFunction(name=name, arguments=arguments))


def _agent(*responses: FakeResponse) -> AgentDefinition:
    return AgentDefinition(
        id="a",
        name="a",
        persona="p",
        llm=FakeLLM(list(responses)),
        tools=ToolRegistry([look, delete]),
        tool_allowlist={"look"},
    )


async def _results(host: Host, agent: AgentDefinition) -> dict[str, str]:
    ran.clear()
    queue = await host.serve(
        ActivityContext(stores=host.stores, resolve_agent=static_agents({"a": agent}))
    )
    await host.run(queue, ThreadInput("a", "t"), "go")
    messages = await host.stores.messages.list_for_thread("a", "t")
    assert messages[-1].content == "done"
    return {str(m.tool_call_id): str(m.content) for m in messages if m.role == "tool"}


async def test_a_tool_off_the_allowlist_is_never_run(host: Host) -> None:
    calls = [_call("ok", "look"), _call("no", "delete")]
    results = await _results(
        host, _agent(FakeResponse(tool_calls=calls), FakeResponse(text="done"))
    )
    assert ran == ["look "] and "not found" in results["no"] and "seen" in results["ok"]


@pytest.mark.parametrize("broken", ['{"text": "cut', '["text"]', '{"text": 1, "text": 2}'])
async def test_a_call_with_unreadable_arguments_is_answered_not_guessed_at(
    host: Host, broken: str
) -> None:
    calls = [_call("bad", "look", broken), _call("ok", "look", '{"text": "here"}')]
    results = await _results(
        host, _agent(FakeResponse(tool_calls=calls), FakeResponse(text="done"))
    )
    assert ran == ["look here"] and "was not run" in results["bad"] and "seen" in results["ok"]
    assert (await host.stores.tool_calls.get("bad")).status is ToolCallStatus.BLOCKED


@pytest.mark.parametrize(
    "answer", [FakeResponse(text="no"), FakeResponse(tool_calls=[_call("c", "delete")])]
)
async def test_the_last_turn_calls_only_its_final_tools(answer: FakeResponse) -> None:
    agent = replace(_agent(answer), final_tools=("look",))
    with pytest.raises(ValueError, match="only"):
        await agent.complete([Message(role="user", content="go")], final_turn=True)


def test_a_payload_cannot_approve_in_a_persons_place() -> None:
    refused = ToolResolution(approved=False, answer="no", payload={"approved": True, "note": 1})
    assert refused.output() == {"approved": False, "answer": "no", "note": 1}
