"""Every observer call may outlive the authority that scheduled the next one."""

from contextlib import asynccontextmanager
from unittest.mock import AsyncMock

import pytest
from worker_fixtures import context

from actant.llm.providers.fake import FakeLLM, FakeResponse
from actant.runtime.cancellation import record_cancelled
from actant.runtime.temporal.activities.runs import RunActivities
from actant.runtime.temporal.types import (
    CompactionConfig,
    InboundMessage,
    RunTurnInput,
    StartRunInput,
)


@pytest.mark.parametrize("stop", ["first", "second", "answer", "control"])
@pytest.mark.parametrize("compact", [False, True])
async def test_observer_cannot_continue_after_cancellation_commits(
    stores, monkeypatch, stop, compact
):
    sent = []

    class Sink:
        async def publish(self, channel, event):
            sent.append(event["type"])
            if event["type"] == "user_message" and event["data"]["content"] == stop:
                await record_cancelled(stores, "a", "t", expected_run_id="r")

    model = FakeLLM([FakeResponse(text="answer")])
    gate = AsyncMock(return_value=None)
    runs = RunActivities(context(stores, model, turn_gate=gate, event_sink=Sink()))
    await runs.start_run(StartRunInput("a", "t", "r", 4))
    if stop == "answer":
        original = stores.thread_transaction
        stopped = False

        @asynccontextmanager
        async def interrupt(*args, **kwargs):
            nonlocal stopped
            async with original(*args, **kwargs) as tx:
                yield tx
                answered = await tx.receipts.ordered("turn", state="answered")
            if answered and not stopped:
                stopped = True
                await record_cancelled(stores, "a", "t", expected_run_id="r")

        monkeypatch.setattr(stores, "thread_transaction", interrupt)
    payload = RunTurnInput(
        "a",
        "t",
        "r",
        "turn",
        1,
        [InboundMessage("first"), InboundMessage("second")],
        context_compaction=CompactionConfig() if compact else None,
    )
    result = await runs.run_turn(payload)
    assert (
        sent
        == ["user_message", "user_message", "turn_start", "assistant_message"][
            : {"first": 1, "second": 2, "answer": 3, "control": 4}[stop]
        ]
    )
    assert len(model.calls) == int(stop in {"answer", "control"})
    assert gate.await_count == int(compact or stop in {"answer", "control"})
    assert bool(result.stop_reason) == (stop != "control")
