"""Admission is one durable choice even when callbacks finish out of order."""

import asyncio
from dataclasses import replace
from unittest.mock import AsyncMock

import pytest
from test_workflow_thread import _EchoTool
from worker_fixtures import context, wait

from actant.runtime.temporal.activities import TemporalRuntimeActivities
from actant.runtime.temporal.types import AdmitDecision, AdmitInput, StartRunInput
from actant.tools.admission import ToolDecision, ToolWaitRequest
from actant.tools.calls import ToolCallRecord, ToolCallStatus


@pytest.mark.parametrize("late", ["exception", "execute", "deny"])
async def test_waiting_winner_survives_overlapping_admission(stores, late):
    entered, release = asyncio.Event(), asyncio.Event()
    sink = AsyncMock()

    class Choice(_EchoTool):
        async def can_execute(self, *args):
            if entered.is_set():
                return ToolDecision.await_human(ToolWaitRequest("approve", "Go?"))
            entered.set()
            await wait(release)
            if late == "exception":
                raise RuntimeError("late")
            return ToolDecision.execute() if late == "execute" else ToolDecision.deny("no")

    ctx = context(stores, tools=[Choice()], event_sink=sink)
    acts = TemporalRuntimeActivities(ctx)
    await acts.runs.start_run(StartRunInput("a", "t", "run", 3))
    record = ToolCallRecord("call", "group", "run", "a", "t", "turn", 1, "echo", {})
    await stores.tool_calls.save(record)
    payload = AdmitInput("a", "t", "run", record.id)
    wrong = await acts.tools.admit_tool(replace(payload, run_id="wrong"))
    assert wrong.decision == AdmitDecision.DENY
    assert await stores.tool_calls.get(record.id) == record
    sink.reset_mock()
    slow = asyncio.create_task(acts.tools.admit_tool(payload))
    try:
        await wait(entered)
        winner = await acts.tools.admit_tool(payload)
        assert winner.decision == AdmitDecision.AWAIT_HUMAN and winner.reason == "Go?"
    finally:
        release.set()
        outcome = await slow
    assert outcome == winner
    ctx.resolve_agent = None
    assert await acts.tools.admit_tool(payload) == winner
    assert (await stores.tool_calls.get(record.id)).status == ToolCallStatus.WAITING
    assert sink.publish.await_count == 1
