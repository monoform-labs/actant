"""Layer 3, the workflow. It decides only what runs next, and beside what. Its steps here are
stand-ins that note when they start and end: no rows, no model, no tools."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Callable
from datetime import timedelta
from uuid import uuid4

import pytest
from temporalio import activity
from temporalio.client import Client, WorkflowFailureError, WorkflowHandle
from temporalio.exceptions import ApplicationError
from temporalio.worker import Worker

from actant.runtime.types.threads import RunOutcome
from actant.infra.temporal import WORKFLOW_RUNNER
from actant.runtime.temporal.types import (
    AdmitDecision,
    AdmitInput,
    AdmitOutcome,
    ExecuteInput,
    ExecuteOutcome,
    ExecuteStatus,
    FinalizedRun,
    FinalizeRunInput,
    OpenedThread,
    ResolveToolInput,
    RunTurnInput,
    StartedRun,
    ThreadRef,
    StartRunInput,
    ThreadInput,
    ToolCallSpec,
    TurnResult,
)
from actant.runtime.temporal.workflow import WORKFLOWS, AgentThreadWorkflow
from actant.settings import ActivityTimeouts, AgentSettings


class _Steps:
    """``turns``: the calls each turn asks for, by name. A name says what becomes of it:
    ``deny``, ``ask`` (a person), ``slow`` (until released), ``unsure`` (admitted once
    released), else it runs."""

    def __init__(self) -> None:
        self.log: list[str] = []
        self.turns: list[list[str]] = [[]]
        self.messages = 1
        self.left: list[FinalizeRunInput] = []
        self.settings = AgentSettings()
        self.tell_within: timedelta | None = None
        self.release = asyncio.Event()
        self.clean_up_fails = self.handler_fails = False

    @activity.defn
    async def open_thread(self, _: ThreadRef) -> OpenedThread:
        return OpenedThread(self.left, self.settings)

    @activity.defn
    async def start_run(self, _: StartRunInput) -> StartedRun | None:
        if self.messages == 0:
            return None
        self.messages -= 1
        self.log.append("run")
        return StartedRun(turn_count=0, max_turns=5)

    @activity.defn
    async def run_turn(self, turn: RunTurnInput) -> TurnResult:
        self.log.append("turn")
        names = self.turns.pop(0) if self.turns else []
        calls = [ToolCallSpec(n, "g", turn.run_id, turn.turn_id, 1, n) for n in names]
        return TurnResult(turn.turn_id, turn.turn_index, calls)

    @activity.defn
    async def admit_tool(self, call: AdmitInput) -> AdmitOutcome:
        if call.tool_call_id == "unsure":
            await self._released()
        decision = {"deny": AdmitDecision.DENY, "ask": AdmitDecision.AWAIT_HUMAN}.get(
            call.tool_call_id, AdmitDecision.EXECUTE
        )
        return AdmitOutcome(call.tool_call_id, decision)

    @activity.defn
    async def execute_tool(self, call: ExecuteInput) -> ExecuteOutcome:
        self.log.append(f"start {call.tool_call_id}")
        if call.tool_call_id.startswith("slow"):
            await self._released()
        self.log.append(f"end {call.tool_call_id}")
        return ExecuteOutcome(call.tool_call_id, ExecuteStatus.COMPLETED)

    @activity.defn
    async def resolve_tool(self, call: ResolveToolInput) -> ExecuteOutcome:
        self.log.append(f"answered {call.tool_call_id}")
        return ExecuteOutcome(call.tool_call_id, ExecuteStatus.COMPLETED)

    @activity.defn
    async def finalize_tool_group(self, group_id: str) -> None:
        self.log.append("group closed")

    @activity.defn
    async def finalize_run(self, run: FinalizeRunInput) -> FinalizedRun:
        self.log.append(run.outcome)
        return FinalizedRun(run.outcome, notify=True)

    @activity.defn
    async def apply_thread_cancellation(self, _: FinalizeRunInput) -> None:
        if self.clean_up_fails:
            raise ApplicationError("cannot", non_retryable=True)
        self.log.append("cleaned up")

    @activity.defn
    async def notify_run_completed(self, _: FinalizeRunInput) -> None:
        if self.handler_fails:
            raise RuntimeError("the app's handler is broken")
        self.tell_within = activity.info().start_to_close_timeout
        self.log.append("told")

    @activity.defn
    async def settle_run(self, run_id: str) -> None:
        self.log.append("settled")

    async def _released(self) -> None:
        async with asyncio.timeout(20):
            while not self.release.is_set():
                activity.heartbeat()
                await asyncio.sleep(0.05)

    async def until(self, done: Callable[[], bool]) -> None:
        async with asyncio.timeout(15):
            while not done():
                await asyncio.sleep(0.02)


class _Thread:
    def __init__(self, client: Client, queue: str) -> None:
        self.client, self.queue = client, queue

    async def start(self) -> WorkflowHandle[AgentThreadWorkflow, None]:
        return await self.client.start_workflow(
            AgentThreadWorkflow.run, ThreadInput("a", "t"), id=self.queue, task_queue=self.queue
        )


@pytest.fixture
def steps() -> _Steps:
    return _Steps()


@pytest.fixture
async def thread(temporal_address: str, steps: _Steps) -> AsyncIterator[_Thread]:
    client, queue = await Client.connect(temporal_address), uuid4().hex
    names = [
        n for n in dir(_Steps) if hasattr(getattr(_Steps, n), "__temporal_activity_definition")
    ]
    async with Worker(
        client,
        task_queue=queue,
        workflows=WORKFLOWS,
        workflow_runner=WORKFLOW_RUNNER,
        activities=[getattr(steps, name) for name in names],
    ):
        yield _Thread(client, queue)


async def test_a_run_ends_in_one_order(steps: _Steps, thread: _Thread) -> None:
    await (await thread.start()).result()
    assert steps.log == ["run", "turn", "completed", "told", "settled"]


async def test_a_wake_with_nothing_to_read_does_nothing(steps: _Steps, thread: _Thread) -> None:
    steps.messages = 0
    await (await thread.start()).result()
    assert steps.log == []


async def test_a_group_runs_side_by_side_and_the_next_turn_waits_for_all_of_it(
    steps: _Steps, thread: _Thread
) -> None:
    steps.turns = [["slow1", "quick", "deny", "slow2"], []]
    handle = await thread.start()
    await steps.until(lambda: {"start slow1", "start slow2", "end quick"} <= set(steps.log))
    assert "group closed" not in steps.log and steps.log.count("turn") == 1
    steps.release.set()
    await handle.result()
    assert "start deny" not in steps.log
    ends = [steps.log.index(f"end {name}") for name in ("slow1", "slow2", "quick")]
    second_turn = len(steps.log) - 1 - steps.log[::-1].index("turn")
    assert max(ends) < steps.log.index("group closed") < second_turn


async def test_a_question_to_a_person_holds_up_none_of_its_siblings(
    steps: _Steps, thread: _Thread
) -> None:
    steps.turns = [["ask", "quick"], []]
    handle = await thread.start()
    await steps.until(lambda: "end quick" in steps.log)
    assert "answered ask" not in steps.log
    await handle.signal("resolve_tool", "ask")
    await handle.result()
    assert steps.log.index("answered ask") < steps.log.index("group closed")


async def test_what_an_earlier_workflow_left_is_done_before_a_new_run(
    steps: _Steps, thread: _Thread
) -> None:
    steps.left = [FinalizeRunInput("a", "t", "old", RunOutcome.FAILED, 1)]
    await (await thread.start()).result()
    assert steps.log == [
        *("failed", "told", "settled"),
        *("run", "turn", "completed", "told", "settled"),
    ]


async def test_an_earlier_run_is_followed_up_with_its_agents_timeouts(
    steps: _Steps, thread: _Thread
) -> None:
    steps.left = [FinalizeRunInput("a", "t", "old", RunOutcome.FAILED, 1)]
    steps.messages, steps.settings = (
        0,
        AgentSettings(activity_timeouts=ActivityTimeouts(tool_s=77)),
    )
    await (await thread.start()).result()
    assert steps.tell_within == timedelta(seconds=77)


async def test_a_cancel_that_could_not_be_cleaned_up_is_still_owed(
    steps: _Steps, thread: _Thread
) -> None:
    steps.left = [FinalizeRunInput("a", "t", "old", RunOutcome.CANCELLED, 1)]
    steps.messages, steps.clean_up_fails = 0, True
    await (await thread.start()).result()
    assert "settled" not in steps.log


async def test_a_broken_completion_handler_does_not_hold_up_the_next_message(
    steps: _Steps, thread: _Thread
) -> None:
    steps.messages, steps.handler_fails = 2, True
    handle = await thread.start()
    await handle.signal("wake")
    try:
        await steps.until(lambda: steps.log.count("run") == 2)
    finally:
        await handle.terminate()


async def test_a_workflow_cancelled_from_outside_still_ends_its_run(
    steps: _Steps, thread: _Thread
) -> None:
    steps.turns = [["ask"]]
    handle = await thread.start()
    await steps.until(lambda: "turn" in steps.log)
    await handle.cancel()
    with pytest.raises(WorkflowFailureError):
        await handle.result()
    assert steps.log == ["run", "turn", "cancelled", "cleaned up", "told", "settled"]


async def test_a_call_slow_to_be_admitted_holds_up_none_of_its_siblings(
    steps: _Steps, thread: _Thread
) -> None:
    steps.turns = [["unsure", "quick"], []]
    handle = await thread.start()
    await steps.until(lambda: "end quick" in steps.log)
    assert "start unsure" not in steps.log and "group closed" not in steps.log
    steps.release.set()
    await handle.result()
    assert steps.log.index("end unsure") < steps.log.index("group closed")
