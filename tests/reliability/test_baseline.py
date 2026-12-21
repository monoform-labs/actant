"""The stable handle can span executions while user messages remain distinct."""

import asyncio

from actant.llm.providers.fake import FakeLLM, FakeResponse
from worker_fixtures import context, transcript, worker


async def test_equal_text_in_two_executions_is_two_requests(stores):
    model = FakeLLM([FakeResponse(text="one"), FakeResponse(text="two")])
    async with worker(context(stores, model)) as (_, send):
        first = await send("same")
        assert await asyncio.wait_for(first.result(), 15) == "stopped"
        second = await send("same")
        assert first.id == second.id and first.run_id != second.run_id
        assert await asyncio.wait_for(second.result(), 15) == "stopped"
    assert await transcript(stores) == [
        ("user", "same"),
        ("assistant", "one"),
        ("user", "same"),
        ("assistant", "two"),
    ]
