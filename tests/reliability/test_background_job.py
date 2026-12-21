"""An asynchronous summary may outlive the requesting execution, within its scope."""

from dataclasses import replace
from unittest.mock import AsyncMock

import pytest
from temporalio.exceptions import ApplicationError
from temporalio.testing import ActivityEnvironment
from test_compaction_authority import select_stop
from worker_fixtures import context

from actant.llm.messages import Message
from actant.llm.providers.fake import FakeLLM, FakeResponse
from actant.runtime.temporal.activities.runs import RunActivities
from actant.runtime.temporal.types import (
    CompactContextInput,
    CompactionConfig,
    FinalizeRunInput,
    InboundMessage,
    RunTurnInput,
    StartRunInput,
)


async def ahead(stores, model, *, owner=None):
    await stores.messages.append_user("a", "t", "old", tag="brief")
    await stores.messages.append_assistant(
        "a", "t", "prior", Message(role="assistant", content="old answer", input_tokens=6200)
    )
    ctx = context(stores, model)
    runs = RunActivities(ctx)
    config = CompactionConfig(background=0.5)
    start = StartRunInput("a", "t", "r", 5)
    payload = RunTurnInput(
        "a", "t", "r", "turn", 1, [InboundMessage("new")], context_compaction=config
    )
    if owner:
        await owner.run(runs.start_run, start)
        result = await owner.run(runs.run_turn, payload)
    else:
        await runs.start_run(start)
        result = await runs.run_turn(payload)
    assert result.summarize and result.summarize.source_revision
    return ctx, runs, CompactContextInput("a", "t", "r", "turn", 1, result.summarize, config)


def model_for_summary():
    return FakeLLM(
        [FakeResponse(text="reply"), FakeResponse(text="summary")], context_window_tokens=10_000
    )


@pytest.mark.parametrize(
    "change",
    ["turn", "index", "policy", "source", "stop", "cancel", "failed", "successor", "valid"],
)
async def test_work_is_bound_to_the_request_and_original_run(stores, change):
    model = model_for_summary()
    ctx, runs, job = await ahead(stores, model)
    if change == "turn":
        job = replace(job, turn_id="other")
    if change == "index":
        job = replace(job, turn_index=2)
    if change == "policy":
        job = replace(job, config=replace(job.config, prompt="other instructions"))
    if change == "source":
        job = replace(job, trigger=replace(job.trigger, source_revision=None))
    if change == "stop":
        await select_stop(stores)
    if change in {"cancel", "failed", "successor"}:
        outcome = {"cancel": "cancelled", "failed": "failed", "successor": "completed"}[change]
        await runs.finalize_run(FinalizeRunInput("a", "t", "r", outcome, 1))
    if change == "successor":
        await runs.start_run(StartRunInput("a", "t", "next", 5))
    resolve = AsyncMock(wraps=ctx.resolve_agent)
    ctx.resolve_agent = resolve
    if change in {"successor", "valid"}:
        summary = await runs.summarize_context(job)
        assert summary.summary == "summary" and len(model.calls) == 2
        return
    with pytest.raises(ApplicationError) as error:
        await runs.summarize_context(job)
    assert error.value.non_retryable and len(model.calls) == 1
    resolve.assert_not_awaited()


@pytest.mark.parametrize(
    "change", ["workflow_id", "workflow_type", "namespace", "task_queue", "local", "valid"]
)
async def test_only_the_summary_workflow_can_run_an_owned_background_job(stores, change):
    owner = ActivityEnvironment()
    model = model_for_summary()
    _, runs, job = await ahead(stores, model, owner=owner)
    child = ActivityEnvironment()
    child.info = replace(
        owner.info,
        workflow_id=f"{owner.info.workflow_id}-summary",
        workflow_run_id="other",
        workflow_type="ContextSummaryWorkflow",
        activity_type="summarize_context",
    )
    if change == "valid":
        assert (await child.run(runs.summarize_context, job)).summary == "summary"
        return
    with pytest.raises(ApplicationError):
        if change == "local":
            await runs.summarize_context(job)
        else:
            child.info = replace(child.info, **{change: "other"})
            await child.run(runs.summarize_context, job)
    assert len(model.calls) == 1
