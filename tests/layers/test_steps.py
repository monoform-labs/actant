"""Layer 2, the steps. A step reads its rows, does one thing and writes its rows, so one run
again after a lost worker leaves what a single run leaves. Real rows, no workflow."""

from __future__ import annotations

import asyncio
import dataclasses
from collections.abc import Awaitable, Callable
from unittest.mock import AsyncMock

import pytest
from temporalio.testing import ActivityEnvironment

from actant.runtime.types.threads import RunOutcome, RunStatus
from actant import tool
from actant.core import JSONObject
from actant.agents import AgentDefinition
from actant.llm.messages import ToolCall, ToolCallFunction
from actant.llm.providers.fake import FakeLLM, FakeResponse
from actant.runtime.compaction import kept_ids
from actant.runtime.stores import RuntimeStores
from actant.runtime.temporal.activities import RunActivities, ToolActivities, runs
from actant.runtime.temporal.activities.context import ActivityContext
from actant.runtime.temporal.types import (
    AdmitInput,
    CompactionTrigger,
    ContextSummary,
    ExecuteInput,
    FinalizeRunInput,
    ResolveToolInput,
    RunTurnInput,
    StartRunInput,
    StoreSummaryInput,
)
from actant.tools import Tool, ToolRegistry, ToolResult
from actant.tools.admission import ToolResolution
from actant.tools.calls import ToolCallStatus
from runtime_fixtures import static_agents

A, T, R = "a", "t", "r"


@tool
async def echo(text: str = "") -> str:
    """Echo."""
    return text


def _call(id: str) -> ToolCall:
    return ToolCall(id=id, function=ToolCallFunction(name="echo", arguments="{}"))


class _Steps:
    """The steps of one run that asks for two tools, in order."""

    def __init__(self, stores: RuntimeStores, tool: Tool = echo) -> None:
        self.stores = stores
        answer = FakeResponse(tool_calls=[_call("c1"), _call("c2")])
        agent = AgentDefinition(
            id=A,
            name=A,
            persona="p",
            llm=FakeLLM([answer, answer]),
            tools=ToolRegistry([tool]),
        )
        context = ActivityContext(stores=stores, resolve_agent=static_agents({A: agent}))
        self.runs, self.tools = RunActivities(context), ToolActivities(context)

    async def start(self) -> object:
        return await self.runs.start_run(StartRunInput(A, T, R, 5))

    async def turn(self) -> object:
        return await self.runs.run_turn(RunTurnInput(A, T, R, "n", 1, take_queued=True))

    async def admit(self) -> object:
        return [await self.tools.admit_tool(AdmitInput(A, T, R, id)) for id in ("c1", "c2")]

    async def execute(self) -> object:
        return [await self.tools.execute_tool(ExecuteInput(A, T, R, id)) for id in ("c1", "c2")]

    async def close_group(self) -> object:
        [group] = {call.group_id for call in await self.stores.tool_calls.get_by_run(R)}
        return await self.tools.finalize_tool_group(group)

    async def finish(self) -> object:
        return await self.runs.finalize_run(FinalizeRunInput(A, T, R, RunOutcome.COMPLETED, 1))

    @property
    def all(self) -> list[Callable[[], Awaitable[object]]]:
        return [self.start, self.turn, self.admit, self.execute, self.close_group, self.finish]


async def _rows(stores: RuntimeStores) -> object:
    """Everything the thread's rows say, but for ids made up as they are written."""
    thread = await stores.threads.get(A, T)
    return (
        thread.status,
        thread.turn_count,
        thread.active_run_id,
        [(r.status, r.turn_count) for r in await stores.runs.list_for_thread(A, T)],
        [(c.id, c.status, c.result) for c in await stores.tool_calls.get_by_run(R)],
        [(m.role, m.content, m.tool_call_id) for m in await stores.messages.list_for_thread(A, T)],
    )


@pytest.mark.parametrize("lost_after", range(6))
async def test_a_step_made_twice_leaves_what_it_leaves_once(
    stores: RuntimeStores, lost_after: int
) -> None:
    steps = _Steps(stores)
    await stores.messages.enqueue(A, T, "go")
    for number, step in enumerate(steps.all):
        await step()
        if number == lost_after:
            before = await _rows(stores)
            await step()
            assert await _rows(stores) == before


async def test_a_summary_recovers_hidden_tags_without_loading_the_full_transcript(
    stores: RuntimeStores, monkeypatch: pytest.MonkeyPatch
) -> None:
    messages = stores.messages
    store = _Steps(stores).runs.compaction.store
    trigger = CompactionTrigger(reason="tokens", tokens=1, images=0)
    await messages.append_user(A, T, "outdated", tag="brief")
    brief = await messages.append_user(A, T, "kept", tag="brief")
    await store(A, T, R, ContextSummary("first", brief.id, None, trigger), [])
    [base] = await messages.list_for_model(A, T)
    cut = await messages.append_user(A, T, "boundary", tag="note")
    tail = await messages.append_user(A, T, "after", tag="brief")

    tags = ["note", "brief"]
    history = await messages.list_for_thread(A, T)
    expected = kept_ids(history, len(history) - 1, tags)
    monkeypatch.setattr(messages, "list_for_thread", AsyncMock(side_effect=AssertionError))
    await store(A, T, R, ContextSummary("second", cut.id, base.id, trigger), tags)
    *kept, _ = await messages.list_for_model(A, T)
    assert [m.id for m in kept] == [*expected, tail.id]


async def test_a_summary_never_hides_a_message_stored_beside_it(
    stores: RuntimeStores, monkeypatch: pytest.MonkeyPatch
) -> None:
    first = await stores.messages.append_user(A, T, "old")
    append = stores.messages.append_compaction

    async def beside(*args: object) -> object:
        await stores.messages.append_user(A, T, "sent meanwhile")
        return await append(*args)  # type: ignore[arg-type]

    monkeypatch.setattr(stores.messages, "append_compaction", beside)
    trigger = CompactionTrigger(reason="tokens", tokens=1, images=0)
    summary = ContextSummary("a summary", through=first.id, base=None, trigger=trigger)
    await _Steps(stores).runs.compaction.store_summary(StoreSummaryInput(A, T, R, summary))
    seen = [str(m.content) for m in await stores.messages.list_for_model(A, T)]
    assert any("sent meanwhile" in content for content in seen)


@pytest.mark.parametrize("attempt", [1, 2])
@pytest.mark.parametrize("safe", [False, True])
async def test_an_answer_is_acted_on_once_unless_the_tool_may_run_again(
    stores: RuntimeStores, monkeypatch: pytest.MonkeyPatch, attempt: int, safe: bool
) -> None:
    """``attempt`` 2: the worker acting on the answer died, perhaps after its effect."""
    acted: list[bool | None] = []

    async def on_resolve(record: object, resolution: ToolResolution, ctx: object) -> ToolResult:
        acted.append(resolution.approved)
        return ToolResult.ok("sent")

    monkeypatch.setattr(echo, "on_resolve", on_resolve)
    monkeypatch.setattr(echo, "retry_safe", safe)
    steps = _Steps(stores)
    await stores.messages.enqueue(A, T, "go")
    await steps.start()
    await steps.turn()
    await stores.tool_calls.update_status("c1", ToolCallStatus.WAITING)
    await stores.tool_calls.answer("c1", ToolResolution(approved=True).to_dict())
    env = ActivityEnvironment()
    env.info = dataclasses.replace(env.info, attempt=attempt)
    for _ in range(2):
        await env.run(steps.tools.resolve_tool, ResolveToolInput(A, T, R, "c1"))
    runs = attempt == 1 or safe
    assert acted == ([True] if runs else [])
    status = (await stores.tool_calls.get("c1")).status
    assert status is (ToolCallStatus.COMPLETED if runs else ToolCallStatus.FAILED)


async def test_an_answer_no_tool_acts_on_survives_a_lost_worker(stores: RuntimeStores) -> None:
    steps = _Steps(stores, Tool("echo", echo.schema))
    await stores.messages.enqueue(A, T, "go")
    await steps.start()
    await steps.turn()
    await stores.tool_calls.update_status("c1", ToolCallStatus.WAITING)
    await stores.tool_calls.answer("c1", ToolResolution(answer="blue").to_dict())
    env = ActivityEnvironment()
    env.info = dataclasses.replace(env.info, attempt=2)
    await env.run(steps.tools.resolve_tool, ResolveToolInput(A, T, R, "c1"))
    call = await stores.tool_calls.get("c1")
    assert call.status is ToolCallStatus.COMPLETED and "blue" in str(call.result)


async def test_an_answer_that_comes_as_the_wait_expires_stands(
    stores: RuntimeStores, monkeypatch: pytest.MonkeyPatch
) -> None:
    steps = _Steps(stores)
    await stores.messages.enqueue(A, T, "go")
    await steps.start()
    await steps.turn()
    for id in ("c1", "c2"):
        await stores.tool_calls.update_status(id, ToolCallStatus.WAITING)
    answer = stores.tool_calls.answer

    async def beaten(id: str, resolution: JSONObject) -> None:
        if id == "c1":
            await answer(id, ToolResolution(answer="blue").to_dict())
        await answer(id, resolution)

    monkeypatch.setattr(stores.tool_calls, "answer", beaten)
    for id in ("c1", "c2"):
        await steps.tools.resolve_tool(ResolveToolInput(A, T, R, id))
    won, expired = [await stores.tool_calls.get(id) for id in ("c1", "c2")]
    assert won.status is ToolCallStatus.COMPLETED and "blue" in str(won.result)
    assert expired.status is ToolCallStatus.FAILED and "timed out" in str(expired.result)


@pytest.mark.parametrize("how", ["raises", "hangs"])
async def test_an_agent_that_cannot_be_resolved_is_a_run_that_says_so(
    stores: RuntimeStores, monkeypatch: pytest.MonkeyPatch, how: str
) -> None:
    async def resolve(agent_id: str, thread_id: str) -> AgentDefinition:
        if how == "hangs":
            await asyncio.sleep(60)
        raise ValueError("broken definition")

    monkeypatch.setattr(runs, "_RESOLVE_S", 0.05)
    await stores.messages.enqueue(A, T, "go")
    steps = RunActivities(ActivityContext(stores=stores, resolve_agent=resolve))
    started = await steps.start_run(StartRunInput(A, T, R, 5))
    assert started is not None and started.error
    assert how == "hangs" or started.error == "broken definition"
    assert (await stores.runs.get(R)).status is RunStatus.ACTIVE
