"""Background storage is optional, even after a run returns."""

import asyncio
from unittest.mock import AsyncMock

import pytest
from test_background_job import model_for_summary
from worker_fixtures import context, wait

from actant.llm.messages import Message
from actant.runtime.local import LocalThreadRuntime
from actant.runtime.temporal.types import CompactionConfig, InboundMessage, ThreadInput


@pytest.mark.parametrize("when", ["ready", "idle", "generation"])
async def test_background_failure_keeps_the_transcript_and_terminal_result(
    stores, monkeypatch, caplog, when
):
    await stores.messages.append_user("a", "t", "old")
    await stores.messages.append_assistant(
        "a", "t", "earlier", Message(role="assistant", content="old answer", input_tokens=6200)
    )
    key = ("a", "t")
    release = asyncio.Event()

    async def completed(event):
        if when == "ready":
            release.set()
            await asyncio.wait_for(driver._summarizing[key], 3)

    driver = LocalThreadRuntime(
        context(stores, model_for_summary(), run_completion_handler=completed)
    )
    original = driver._runs.summarize_context

    async def produce(job):
        await wait(release)
        if when == "generation":
            raise OSError("private prompt")
        return await original(job)

    store = AsyncMock(side_effect=OSError("private prompt"))
    monkeypatch.setattr(driver._runs, "store_summary", store)
    monkeypatch.setattr(driver._runs, "summarize_context", produce)
    try:
        result = await driver.run(
            ThreadInput(*key, context_compaction=CompactionConfig(background=0.5)),
            [InboundMessage("new")],
        )
        assert result.outcome == "completed"
        if when != "ready":
            task = driver._summarizing[key]
            release.set()
            await asyncio.wait_for(task, 4)
    finally:
        release.set()
    assert not driver._summarizing
    assert store.await_count == int(when != "generation")
    assert [m.content for m in await stores.messages.list_for_thread(*key)] == [
        "old",
        "old answer",
        "new",
        "reply",
    ]
    assert "background_failed" in caplog.text and "OSError" in caplog.text
    assert "private prompt" not in caplog.text


async def test_a_cancelled_summary_cannot_cancel_a_new_run(stores):
    driver = LocalThreadRuntime(context(stores))

    async def abandoned():
        raise asyncio.CancelledError()

    task = asyncio.create_task(abandoned())
    await asyncio.wait({task})
    driver._summarizing["a", "t"] = task
    result = await driver.run(ThreadInput("a", "t"), [InboundMessage("go")])
    assert result.outcome == "completed"
    assert not driver._summarizing
