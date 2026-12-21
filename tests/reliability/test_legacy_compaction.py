"""Older foreground requests had only carried IDs. Never infer the end from a new tail."""

from dataclasses import replace

import pytest
from worker_fixtures import context

from actant.llm.messages import Message
from actant.llm.providers.fake import FakeLLM, FakeResponse
from actant.runtime.temporal.activities.runs import RunActivities
from actant.runtime.temporal.types import CompactContextInput, CompactionTrigger
from actant.runtime.types.threads import ThreadStatus


@pytest.mark.parametrize(
    "case", ["append", "missing", "empty", "first", "reordered", "carried", "current"]
)
async def test_only_a_recoverable_legacy_prefix_can_be_replaced(stores, case):
    model = FakeLLM([FakeResponse(text="summary")], context_window_tokens=10_000)
    runs = RunActivities(context(stores, model))
    thread = await stores.threads.get_or_create("a", "t")
    await stores.runs.create("a", "t", run_id="r", max_turns=4)
    await stores.threads.update(replace(thread, status=ThreadStatus.ACTIVE, active_run_id="r"))
    carried = []
    if case != "empty":
        question = await stores.messages.append_user("a", "t", "question")
        await stores.messages.append_assistant(
            "a", "t", "past", Message(role="assistant", content="done")
        )
        if case != "current":
            report = await stores.messages.append_user("a", "t", "new", tag="report")
            if case == "missing":
                carried = ["gone"]
            if case == "first":
                carried = [question.id]
            if case == "carried":
                carried = [report.id]
            if case == "reordered":
                carried = [report.id, question.id]
    trigger = CompactionTrigger("tokens", 9200, 0, carried)
    payload = CompactContextInput("a", "t", "r", "turn", 1, trigger)
    result = await runs.compact_context(payload)
    if case not in {"append", "carried", "current"}:
        assert result is None and not model.calls
        return
    assert result and await runs.compact_context(payload) == result and len(model.calls) == 1
    assert not any(m.tag == "report" for m in model.calls[0][1])
    visible = await stores.messages.list_for_model("a", "t")
    assert [m.content for m in visible if m.tag == "report"] == (
        [] if case == "current" else ["new"]
    )


async def test_a_new_run_cannot_skip_measurement_with_a_legacy_job(stores):
    from actant.runtime.temporal.types import StartRunInput

    model = FakeLLM([FakeResponse(text="summary")], context_window_tokens=10_000)
    runs = RunActivities(context(stores, model))
    await runs.start_run(StartRunInput("a", "t", "r", 3))
    await stores.messages.append_assistant(
        "a", "t", "past", Message(role="assistant", content="done")
    )
    trigger = CompactionTrigger("tokens", 9200, 0)
    assert (
        await runs.compact_context(CompactContextInput("a", "t", "r", "turn", 1, trigger)) is None
    )
    assert not model.calls
