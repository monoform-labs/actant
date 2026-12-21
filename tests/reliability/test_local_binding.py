"""A local driver may itself be hosted inside a retried application activity."""

from dataclasses import replace
from unittest.mock import AsyncMock

import pytest
from temporalio import activity
from temporalio.testing import ActivityEnvironment
from test_workflow_thread import _tool_call
from worker_fixtures import context

from actant import tool
from actant.llm.providers.fake import FakeLLM, FakeResponse
from actant.runtime import effects
from actant.runtime.addresses import receiving_route
from actant.runtime.local import LocalThreadRuntime
from actant.runtime.temporal import generations
from actant.runtime.temporal.types import InboundMessage, ThreadInput
from actant.tools.calls import ToolCallStatus


def parent(attempt=2):
    env = ActivityEnvironment()
    env.info = replace(
        env.info,
        workflow_id="host",
        workflow_run_id="remote",
        workflow_type="RenderProject",
        activity_type="trace",
        attempt=attempt,
    )
    return env


@pytest.mark.parametrize("attempt", [1, 2, 3])
async def test_host_attempt_cannot_change_local_tool_authority(stores, attempt):
    calls = []
    seen = []

    @tool(retry_safe=True)
    async def trace() -> str:
        """Perform only this new local operation."""
        calls.append(activity.info().attempt)
        return "done"

    tool_call = _tool_call("trace")
    model = FakeLLM([FakeResponse(tool_calls=[tool_call]), FakeResponse(text="ok")])
    driver = LocalThreadRuntime(context(stores, model, [trace]))

    async def host():
        before = receiving_route()
        result = await driver.run(ThreadInput("a", "t"), [InboundMessage("draw")])
        assert receiving_route() == before and before and before[1] == "host"
        seen.append(result.outcome)

    await parent(attempt).run(host)
    assert calls == [attempt] and seen == ["completed"]
    record = await stores.tool_calls.get(tool_call.id)
    assert record.status == ToolCallStatus.COMPLETED
    async with stores.thread_transaction("a", "t") as tx:
        owner = await generations.current(tx)
        assert (
            owner and not owner.scope and owner.workflow_id is None and owner.execution_id is None
        )
        run = await tx.receipts.get("owner", "current")
        assert run and run.ready_at is None
        effect = await effects.lookup(tx, tool_call.id)
        assert effect and effect.attempt == 1 and effect.state == effects.EffectState.COMPLETED


@pytest.mark.parametrize("inside", [True, False])
async def test_local_callback_remains_local_after_its_host_returns(stores, inside):
    handler = AsyncMock(side_effect=[RuntimeError("offline"), None])
    driver = LocalThreadRuntime(context(stores, run_completion_handler=handler))
    with pytest.raises(RuntimeError, match="offline"):
        await parent().run(driver.run, ThreadInput("a", "t"), [InboundMessage("go")])
    [run] = await stores.runs.list_for_thread("a", "t")
    if inside:
        assert await parent(3).run(driver.retry_completion, "a", "t", run.id)
    else:
        assert await driver.retry_completion("a", "t", run.id)
    assert handler.await_count == 2 and not await driver.retry_completion("a", "t", run.id)


@pytest.mark.parametrize("retry_safe", [False, True])
async def test_retried_host_cannot_repeat_an_unprotected_effect_in_a_fresh_local_run(
    stores, retry_safe
):
    calls = []

    @tool(retry_safe=retry_safe)
    async def trace() -> str:
        """Submit a change."""
        calls.append(activity.info().attempt)
        return "ok"

    ids = []
    for attempt in (1, 2):
        # The hosting activity can lose its reply after the local run committed.
        call = _tool_call("trace")
        ids.append(call.id)
        model = FakeLLM([FakeResponse(tool_calls=[call]), FakeResponse(text="done")])
        local = LocalThreadRuntime(context(stores, model, [trace]))
        await parent(attempt).run(local.run, ThreadInput("a", "t"), [InboundMessage("go")])

    assert calls == ([1, 2] if retry_safe else [1])
    saved = await stores.tool_calls.get(ids[1])
    if retry_safe:
        assert saved.status == ToolCallStatus.COMPLETED
    else:
        assert saved.status == ToolCallStatus.BLOCKED and "retry_safe" in str(saved.result)
        async with stores.thread_transaction("a", "t") as tx:
            assert await effects.lookup(tx, saved.id) is None
