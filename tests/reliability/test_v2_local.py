"""Callback re-entry and local wait calls."""

import pytest
from actant.llm.providers.fake import FakeLLM, FakeResponse
from actant.runtime.local import LocalThreadRuntime
from actant.runtime.temporal.types import InboundMessage, ThreadInput
from worker_fixtures import context


@pytest.mark.parametrize("same_instance", [True, False], ids=["same", "new"])
async def test_callback_can_start_next_local_run(stores, same_instance):
    count = 0
    following = []

    async def ended(completion):
        nonlocal count
        count += 1
        if count == 1:
            thread = await stores.threads.get("a", "t")
            assert thread.active_run_id is None
            runtime = first if same_instance else LocalThreadRuntime(ctx)
            following.append(await runtime.run(payload, [InboundMessage("next")]))

    llm = FakeLLM([FakeResponse(text="one"), FakeResponse(text="two")])
    ctx = context(stores, llm, run_completion_handler=ended)
    first = LocalThreadRuntime(ctx)
    payload = ThreadInput("a", "t", 4)
    await first.run(payload, [InboundMessage("first")])
    assert following[0].outcome.value == "completed"
    assert count == 2
