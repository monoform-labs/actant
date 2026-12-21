"""Only the measured foreground request can authorize a summary."""

from dataclasses import replace
from unittest.mock import AsyncMock

import pytest
from test_compaction_authority import measured

from actant.llm.providers.fake import FakeLLM, FakeResponse


@pytest.mark.parametrize(
    "change", ["through", "source", "keep", "prompt", "carried", "count", "valid"]
)
async def test_foreground_job_cannot_change_its_source_or_policy(stores, change):
    model = FakeLLM([FakeResponse(text="actual")], context_window_tokens=10_000)
    ctx, runs, job = await measured(stores, model)
    original = job
    if change == "through":
        newest = await stores.messages.append_user("a", "t", "direct", tag="report")
        job = replace(job, trigger=replace(job.trigger, source_revision=None, through=newest.id))
    if change == "source":
        job = replace(job, trigger=replace(job.trigger, source_revision=None))
    if change == "keep":
        job = replace(job, config=replace(job.config, keep=["other"]))
    if change == "prompt":
        job = replace(job, config=replace(job.config, prompt="do something else"))
    if change == "carried":
        job = replace(job, trigger=replace(job.trigger, carried=["wrong"]))
    if change == "count":
        job = replace(job, trigger=replace(job.trigger, tokens=1))
    resolver = AsyncMock(wraps=ctx.resolve_agent)
    ctx.resolve_agent = resolver
    if change != "valid":
        assert await runs.compact_context(job) is None
        assert not model.calls
        resolver.assert_not_awaited()

    outcome = await runs.compact_context(original)
    assert outcome is not None and await runs.compact_context(original) == outcome
    assert len(model.calls) == 1
    if change == "through":
        rows = await stores.messages.list_for_model("a", "t")
        assert any(m.tag == "report" and m.content == "direct" for m in rows)
