"""The receiver checks what the authorized child returned, even after another run."""

from dataclasses import replace

import pytest
from test_background_job import ahead, model_for_summary

from actant.llm.providers.fake import FakeLLM, FakeResponse
from actant.runtime.temporal.types import (
    FinalizeRunInput,
    InboundMessage,
    RunTurnInput,
    StartRunInput,
    StoreSummaryInput,
)


@pytest.mark.parametrize(
    "change",
    [
        "body",
        "through",
        "missing",
        "trigger",
        "policy",
        "receiver",
        "cancel",
        "clear",
        "valid",
        "successor",
    ],
)
async def test_apply_only_the_issued_summary_and_preserve_later_notes(stores, change):
    model = model_for_summary()
    _, runs, job = await ahead(stores, model)
    issued = await runs.summarize_context(job)
    before = await stores.messages.list_for_model("a", "t")
    note = await stores.messages.append_user("a", "t", "late", tag="report")
    await runs.finalize_run(
        FinalizeRunInput("a", "t", "r", "cancelled" if change == "cancel" else "completed", 1)
    )
    message = StoreSummaryInput("a", "t", "r", issued, job.config)
    if change == "body":
        message = replace(message, summary=replace(issued, summary="wrong"))
    if change == "through":
        message = replace(message, summary=replace(issued, through=note.id))
    if change == "missing":
        message = replace(message, summary=replace(issued, through="missing"))
    if change == "trigger":
        message = replace(
            message, summary=replace(issued, trigger=replace(issued.trigger, source_revision=None))
        )
    if change == "clear":
        message = replace(
            message,
            summary=replace(
                issued, trigger=replace(issued.trigger, through=None, source_revision=None)
            ),
        )
    if change == "policy":
        message = replace(message, config=replace(job.config, keep=["new"]))
    if change == "receiver":
        message = replace(message, run_id="missing")
    if change == "successor":
        await runs.start_run(StartRunInput("a", "t", "next", 5))
        await runs.finalize_run(FinalizeRunInput("a", "t", "next", "completed", 1))
    await runs.store_summary(message)
    await runs.store_summary(message)
    visible = await stores.messages.list_for_model("a", "t")
    valid = change in {"valid", "successor"}
    assert sum(m.kind == "compaction" for m in visible) == int(valid)
    expected = before[2:] if valid else before
    assert [m.id for m in visible if m.kind == "message"] == [*(m.id for m in expected), note.id]
    assert len(model.calls) == 2


@pytest.mark.parametrize("valid", [True, False])
async def test_signal_delivered_to_successor_requires_the_same_proof(stores, valid):
    model = FakeLLM(
        [FakeResponse(text="reply"), FakeResponse(text="summary"), FakeResponse(text="next")],
        context_window_tokens=10_000,
    )
    _, runs, job = await ahead(stores, model)
    issued = await runs.summarize_context(job)
    await runs.finalize_run(FinalizeRunInput("a", "t", "r", "completed", 1))
    await runs.start_run(StartRunInput("a", "t", "n", 5))
    summary = issued if valid else replace(issued, summary="unrelated result")
    await runs.run_turn(
        RunTurnInput(
            "a",
            "t",
            "n",
            "next",
            2,
            [InboundMessage("later")],
            context_compaction=job.config,
            summary=summary,
        )
    )
    rows = await stores.messages.list_for_model("a", "t")
    assert sum(m.kind == "compaction" for m in rows) == int(valid)
    assert all("unrelated result" not in str(m.content) for m in model.calls[-1][1])
    assert [m.content for m in rows[-2:]] == ["later", "next"]
