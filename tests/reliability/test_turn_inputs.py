"""Verify admission before resolution, gate callbacks and transcript writes."""

from dataclasses import replace
from unittest.mock import AsyncMock, Mock

import pytest
from temporalio.exceptions import ApplicationError
from worker_fixtures import context, transcript
from temporalio.testing import ActivityEnvironment

from actant.llm.providers.fake import FakeLLM, FakeResponse
from actant.runtime import admission, AgentRuntime
from actant.runtime.temporal.activities.runs import RunActivities
from actant.runtime.temporal.types import CompactionConfig, RunTurnInput, StartRunInput


@pytest.mark.parametrize("measuring", [False, True])
@pytest.mark.parametrize(
    "change",
    [
        "changed",
        "partial",
        "missing",
        "duplicate",
        "unclaimed",
        "run_id",
        "generation",
        "execution_id",
        "turn_id",
        "scope",
        "workflow_id",
        "subject",
        "control",
    ],
)
async def test_new_turn_cannot_use_unverified_input(stores, change, measuring):
    model = FakeLLM([FakeResponse(text="reply")])
    gate, sink = AsyncMock(return_value=None), AsyncMock()
    ctx = context(stores, model, turn_gate=gate, event_sink=sink)
    runs = RunActivities(ctx)
    env = ActivityEnvironment()
    runtime = AgentRuntime(client=Mock(namespace=env.info.namespace), stores=stores)
    env.info = replace(
        env.info, workflow_id=runtime._workflow_id("a", "t"), task_queue=runtime.config.task_queue
    )

    async def admit(key):
        async with stores.thread_transaction("a", "t") as tx:
            await runtime.admit_message(tx, key, key=key)
            saved = await admission.accepted_message(tx, key)
            assert saved
            return saved[1]

    message = await admit("question")
    await env.run(runs.start_run, StartRunInput("a", "t", "run", 3, opening=[message]))
    resolve = AsyncMock(wraps=ctx.resolve_agent)
    ctx.resolve_agent = resolve

    offered = [message]
    if change == "changed":
        offered = [replace(message, content="different")]
    elif change == "partial":
        offered = [replace(message, request_id=None)]
    elif change == "missing":
        offered = [replace(message, request_id="unknown")]
    elif change == "duplicate":
        offered.append(message)
    elif change == "unclaimed":
        offered.append(await admit("later"))
    elif change != "control":
        async with stores.thread_transaction("a", "t") as tx:
            row = await tx.receipts.get("inbox", message.request_id)
            assert row
            item = admission.decode(tx, row)
            if change == "scope":
                row = replace(row, scope="different")
            elif change == "subject":
                row = replace(row, position=100)
            else:
                changed = replace(
                    item.receipt, **{change: 7 if change == "generation" else "other"}
                )
                row = admission.encode(replace(item, receipt=changed), scope=row.scope)
            await tx.receipts.put(row)
    payload = RunTurnInput(
        "a",
        "t",
        "run",
        "turn",
        1,
        offered,
        context_compaction=CompactionConfig() if measuring else None,
    )
    if change == "control":
        await env.run(runs.run_turn, payload)
        assert await transcript(stores) == [("user", "question"), ("assistant", "reply")]
        return
    with pytest.raises(ApplicationError):
        await env.run(runs.run_turn, payload)
    assert await transcript(stores) == []
    assert not model.calls
    gate.assert_not_awaited()
    resolve.assert_not_awaited()
    sink.publish.assert_not_awaited()
    async with stores.thread_transaction("a", "t") as tx:
        assert not await tx.receipts.ordered("turn")
