"""One turn's tool calls run side by side, whatever becomes of each, and the next turn waits
for all of them."""

from __future__ import annotations

import asyncio
from collections import Counter

import pytest

from actant import tool
from actant.agents import AgentDefinition
from actant.llm.providers.fake import FakeLLM, FakeResponse
from actant.runtime.temporal.activities.context import ActivityContext
from actant.runtime.temporal.activities.tools import TOOL_INTERRUPTED
from actant.tools.admission import ToolResolution
from actant.runtime.temporal.types import ThreadInput
from actant.runtime.temporal.workflow import AgentThreadWorkflow
from actant.runtime.types.threads import RunStatus
from actant.tools import ToolRegistry
from actant.tools.calls import TERMINAL, ToolCallStatus
from runtime_fixtures import Host, static_agents
from test_workflow_thread import _AGENT, _THREAD, _ApprovalTool, _tool_call, _wait_for

_NAMES = ("quick", "meets_a", "meets_b", "breaks", "unsaved", "needs_approval")


class _Group:
    """Six calls of one turn: two that finish only if they overlap, one that raises, one whose
    result is lost once, one a person must approve, and a quick one."""

    def __init__(self, host: Host, monkeypatch: pytest.MonkeyPatch) -> None:
        self.stores = host.stores
        self.ran: Counter[str] = Counter()
        self.calls = {name: _tool_call(name) for name in _NAMES}
        self.llm = FakeLLM(
            [FakeResponse(tool_calls=list(self.calls.values())), FakeResponse(text="done")]
        )
        arrived = [asyncio.Event(), asyncio.Event()]

        @tool
        async def quick() -> str:
            """Return at once."""
            self.ran["quick"] += 1
            return "quick"

        @tool
        async def meets_a() -> str:
            """Wait for meets_b."""
            self.ran["meets_a"] += 1
            arrived[0].set()
            await asyncio.wait_for(arrived[1].wait(), 5)
            return "met"

        @tool
        async def meets_b() -> str:
            """Wait for meets_a."""
            self.ran["meets_b"] += 1
            arrived[1].set()
            await asyncio.wait_for(arrived[0].wait(), 5)
            return "met"

        @tool
        async def breaks() -> str:
            """Raise."""
            self.ran["breaks"] += 1
            raise RuntimeError("no such part")

        @tool
        async def unsaved() -> str:
            """Return a result the store loses once."""
            self.ran["unsaved"] += 1
            return "saved?"

        self.tools = [quick, meets_a, meets_b, breaks, unsaved, _ApprovalTool()]
        store, lost = self.stores.tool_calls, [ConnectionError("database restarted")]
        update_status = store.update_status

        async def lossy(tc_id: str, status: ToolCallStatus, **values: object) -> bool:
            if tc_id == self.calls["unsaved"].id and status is ToolCallStatus.COMPLETED and lost:
                raise lost.pop()
            return await update_status(tc_id, status, **values)  # type: ignore[arg-type]

        monkeypatch.setattr(store, "update_status", lossy)

    def agent(self) -> AgentDefinition:
        return AgentDefinition(
            id=_AGENT, name="a", persona="p", llm=self.llm, tools=ToolRegistry(self.tools)
        )

    async def status(self, name: str) -> ToolCallStatus | None:
        by_id = {c.id: c.status for c in await self.stores.tool_calls.get_by_run(await self.run())}
        return by_id.get(self.calls[name].id)

    async def run(self) -> str:
        runs = await self.stores.runs.list_for_thread(_AGENT, _THREAD)
        return runs[0].id if runs else ""

    async def only_the_approval_is_open(self) -> bool:
        statuses = {name: await self.status(name) for name in _NAMES}
        waiting = statuses.pop("needs_approval") is ToolCallStatus.WAITING
        return waiting and all(status in TERMINAL for status in statuses.values())

    async def results(self) -> dict[str, str]:
        """Each call's result in the transcript; a call answered twice, or never, fails."""
        messages = await self.stores.messages.list_for_thread(_AGENT, _THREAD)
        answers = [(m.tool_call_id, str(m.content)) for m in messages if m.role == "tool"]
        assert sorted(str(i) for i, _ in answers) == sorted(c.id for c in self.calls.values())
        by_id = dict(answers)
        return {name: by_id[call.id] for name, call in self.calls.items()}


async def test_one_group_with_every_kind_of_call(
    host: Host, monkeypatch: pytest.MonkeyPatch
) -> None:
    group = _Group(host, monkeypatch)
    queue = await host.serve(
        ActivityContext(stores=host.stores, resolve_agent=static_agents({_AGENT: group.agent()}))
    )
    running = asyncio.create_task(host.run(queue, ThreadInput(_AGENT, _THREAD), "go"))
    # Every other call is over while one still waits, and the model has not been asked again.
    await _wait_for(group.only_the_approval_is_open)
    assert len(group.llm.calls) == 1
    handle = host.client.get_workflow_handle(f"{queue}-{_THREAD}")
    asked = group.calls["needs_approval"].id
    await host.stores.tool_calls.answer(asked, ToolResolution(approved=True).to_dict())
    await handle.signal(
        AgentThreadWorkflow.resolve_tool,
        group.calls["needs_approval"].id,
    )
    run = await running
    assert run.status is RunStatus.IDLE and len(group.llm.calls) == 2
    results = await group.results()
    assert "met" in results["meets_a"] and "met" in results["meets_b"]
    assert "no such part" in results["breaks"] and TOOL_INTERRUPTED in results["unsaved"]
    assert group.ran == {name: 1 for name in _NAMES[:-1]}  # none was run twice


async def test_a_cancel_in_the_middle_of_a_group_answers_every_call_once(
    host: Host, monkeypatch: pytest.MonkeyPatch
) -> None:
    group = _Group(host, monkeypatch)
    queue = await host.serve(
        ActivityContext(stores=host.stores, resolve_agent=static_agents({_AGENT: group.agent()}))
    )
    running = asyncio.create_task(host.run(queue, ThreadInput(_AGENT, _THREAD), "go"))
    await _wait_for(group.only_the_approval_is_open)
    before = await host.stores.tool_calls.get(group.calls["quick"].id)
    assert await host.stores.threads.cancel(_AGENT, _THREAD) is not None
    handle = host.client.get_workflow_handle(f"{queue}-{_THREAD}")
    await handle.signal(AgentThreadWorkflow.cancel, await group.run())
    run = await running
    assert run.status is RunStatus.CANCELLED and len(group.llm.calls) == 1
    results = await group.results()
    assert "cancel" in results["needs_approval"].lower() and "quick" in results["quick"]
    assert (await host.stores.tool_calls.get(before.id)).result == before.result
