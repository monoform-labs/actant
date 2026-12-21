"""A foreground summary is a model operation owned by the currently selected turn."""

from dataclasses import replace
from unittest.mock import AsyncMock

import pytest
from temporalio.testing import ActivityEnvironment
from test_turn_authority import displace
from worker_fixtures import context

from actant.llm.messages import Message
from actant.llm.providers.fake import FakeLLM, FakeResponse
from actant.runtime import stops
from actant.runtime.temporal.activities.runs import RunActivities
from actant.runtime.temporal.types import (
    CompactContextInput,
    CompactionConfig,
    InboundMessage,
    RunTurnInput,
    StartRunInput,
)


async def measured(stores, model, config=CompactionConfig()):
    await stores.messages.append_user("a", "t", "original", tag="brief")
    await stores.messages.append_assistant(
        "a", "t", "past", Message(role="assistant", content="done", input_tokens=9500)
    )
    ctx = context(stores, model)
    runs = RunActivities(ctx)
    await runs.start_run(StartRunInput("a", "t", "r", 3))
    request = RunTurnInput(
        "a", "t", "r", "turn", 1, [InboundMessage("now")], context_compaction=config
    )
    trigger = (await runs.run_turn(request)).compaction
    assert trigger and trigger.source_revision
    return ctx, runs, CompactContextInput("a", "t", "r", "turn", 1, trigger, config)


async def select_stop(stores):
    async with stores.thread_transaction("a", "t") as tx:
        await stops.select(tx, operation_id="stop", request_id=None, workflow_id="w", scope="")


@pytest.mark.parametrize("change", ["worker", "head", "owner", "turn", "stop", "control"])
async def test_stale_measurement_cannot_spend_a_provider_request(stores, change):
    model = FakeLLM([FakeResponse(text="summary")], context_window_tokens=10_000)
    ctx, runs, job = await measured(stores, model)
    if change in {"head", "owner"}:
        await displace(stores, current=change == "head")
    if change == "turn":
        job = replace(job, turn_id="other")
    if change == "stop":
        await select_stop(stores)
    resolve = AsyncMock(wraps=ctx.resolve_agent)
    ctx.resolve_agent = resolve
    if change == "worker":
        worker = ActivityEnvironment()
        worker.info = replace(
            worker.info, activity_type="compact_context", workflow_type="AgentThreadWorkflow"
        )
        result = await worker.run(runs.compact_context, job)
    else:
        result = await runs.compact_context(job)
    valid = change == "control"
    assert bool(result) == valid and len(model.calls) == int(valid)
    if not valid:
        resolve.assert_not_awaited()
    rows = await stores.messages.list_for_thread("a", "t")
    assert sum(m.kind == "compaction" for m in rows) == int(valid)


@pytest.mark.parametrize("at", ["assets", "model", "fallback", "store", "displaced"])
async def test_recheck_before_each_provider_and_before_commit(stores, at):
    class Model(FakeLLM):
        async def complete(self, *args, **kwargs):
            value = await super().complete(*args, **kwargs)
            if len(self.calls) == 1:
                if at in {"model", "fallback"}:
                    await select_stop(stores)
                if at == "displaced":
                    await displace(stores, current=True)
            return value

    model = Model(
        [FakeResponse(text="summary", output_tokens=4000), FakeResponse(text="extra")],
        context_window_tokens=10_000,
    )
    config = CompactionConfig(summary_tokens=3500 if at == "fallback" else None)
    ctx, runs, job = await measured(stores, model, config)
    prepared = []

    async def prepare(messages):
        prepared.append(True)
        if (at == "assets" and len(prepared) == 1) or (at == "store" and len(prepared) == 2):
            await select_stop(stores)
        return messages

    ctx.message_preprocessor = prepare
    assert await runs.compact_context(job) is None
    assert len(model.calls) == int(at != "assets")
    assert len(prepared) == (2 if at == "store" else 1)
    assert len(await stores.messages.list_for_thread("a", "t")) == 2
