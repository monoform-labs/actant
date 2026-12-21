"""The last tool group has no next turn at which to observe a stop."""

import asyncio
from unittest.mock import AsyncMock

import pytest
from temporalio.worker import Replayer
from test_workflow_thread import _tool_call
from worker_fixtures import context, worker

from actant import tool
from actant.llm.providers.fake import FakeLLM, FakeResponse
from actant.runtime import effects, stops
from actant.runtime.local import LocalThreadRuntime
from actant.runtime.temporal.generations import current
from actant.runtime.temporal.types import InboundMessage, ThreadInput
from actant.runtime.temporal.workflow import AgentThreadWorkflow
from actant.tools.base import ToolResult


@pytest.mark.parametrize(
    "temporal,boundary",
    [(w, b) for w in [True, False] for b in ["admission", "builder", "effect", "terminal"]]
    + [(True, "prompt")],
)
async def test_last_group_cooperates_with_stop_before_any_rpc(
    stores, monkeypatch, temporal, boundary
):
    async def select():
        async with stores.thread_transaction("a", "t") as tx:
            owner = await current(tx)
            assert owner
            await stops.select(
                tx,
                operation_id="stop",
                request_id=None,
                workflow_id=owner.workflow_id or "wf",
                scope=owner.scope,
            )

    class Sink:
        async def publish(self, channel, event):
            if boundary == "prompt" and event["type"] == "tool_waiting":
                await select()

    seen = []

    @tool(approval="Confirm?" if boundary == "prompt" else None)
    async def place() -> ToolResult:
        """Report a submitted operation."""
        seen.append("placed")
        if boundary in ("effect", "terminal"):
            await select()
        return ToolResult.ok("sent", terminal=boundary == "terminal")

    build = place.build
    attempts = 0

    async def pause(*args):
        nonlocal attempts
        attempts += 1
        if (boundary, attempts) in [("admission", 1), ("builder", 2)]:
            await select()
        return await build(*args)

    monkeypatch.setattr(place, "build", pause)
    call = _tool_call("place")
    model = FakeLLM([FakeResponse(tool_calls=[call])])
    ended, children = AsyncMock(), AsyncMock(return_value=True)
    ctx = context(
        stores,
        model,
        [place],
        run_completion_handler=ended,
        cancel_descendants=children,
        event_sink=Sink(),
    )
    if temporal:
        async with worker(ctx, max_turns_per_run=1, external_resolution_timeout_seconds=1) as (
            _,
            send,
        ):
            handle = await send("go")
            result = await asyncio.wait_for(handle.result(), 12)
            history = await handle.fetch_history()
            await Replayer(workflows=[AgentThreadWorkflow]).replay_workflow(history)
            assert result == "cancelled"
            assert not any(e.HasField("timer_started_event_attributes") for e in history.events)
    else:
        outcome = await LocalThreadRuntime(ctx).run(
            ThreadInput("a", "t", 1), [InboundMessage("go")]
        )
        assert outcome.outcome == "cancelled" and outcome.turn_count == 1
    assert seen == (["placed"] if boundary in ("effect", "terminal") else [])
    assert len(model.calls) == 1
    ended.assert_awaited_once()
    assert ended.await_args and ended.await_args.args[0].outcome == "cancelled"
    children.assert_awaited_once()
    async with stores.thread_transaction("a", "t") as tx:
        stop = await stops.lookup(tx, "stop")
        assert stop and stop.state == "confirmed"
        assert stop.run_id and not await effects.unresolved(tx, stop.run_id)
    rows = await stores.messages.list_for_thread("a", "t")
    [reply] = [m for m in rows if m.role == "tool"]
    assert reply.tool_call_id == call.id
    assert ("sent" if seen else "cancelled") in str(reply.content)
