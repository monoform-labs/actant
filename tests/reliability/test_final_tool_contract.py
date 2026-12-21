"""A provider may accept allowed_tools and still return an unusable answer."""

import asyncio
from dataclasses import replace
from unittest.mock import AsyncMock

import pytest
from test_workflow_thread import _tool_call
from worker_fixtures import context, transcript, worker

from actant import tool
from actant.llm.providers.fake import FakeLLM, FakeResponse
from actant.runtime.local import LocalThreadRuntime
from actant.runtime.temporal.types import InboundMessage, ThreadInput


class LooseProvider(FakeLLM):
    asked: tuple[str, ...] = ()

    async def complete(self, *args, **kwargs):
        self.asked = kwargs.pop("allowed_tools", ())
        return await super().complete(*args, **kwargs)


@pytest.mark.parametrize("local", [True, False])
@pytest.mark.parametrize("names", [(), ("write",), ("finish", "write"), ("finish",)])
async def test_validate_the_entire_final_answer_before_persisting_calls(stores, local, names):
    seen = []

    @tool
    async def write() -> str:
        """Make a change."""
        seen.append("write")
        return "ok"

    @tool
    async def finish() -> str:
        """Finish."""
        seen.append("finish")
        return "ok"

    response = FakeResponse(text="done", tool_calls=[_tool_call(name) for name in names])
    model = LooseProvider([response])
    ctx = context(stores, model, [write, finish])
    agent = replace(await ctx.agent("a", "t"), final_tools=("finish",), max_turns_per_thread=1)
    ctx.resolve_agent = AsyncMock(return_value=agent)

    if local:
        await LocalThreadRuntime(ctx).run(ThreadInput("a", "t"), [InboundMessage("question")])
    else:
        async with worker(ctx) as (_, send):
            await asyncio.wait_for((await send("question")).result(), 15)

    assert model.asked == ("finish",) and len(model.calls[0][2]) == 2
    [run] = await stores.runs.list_for_thread("a", "t")
    calls = await stores.tool_calls.get_by_run(run.id)
    if names == ("finish",):
        assert seen == ["finish"] and run.turn_count == 1 and len(calls) == 1
    else:
        assert not seen and not calls
        assert run.status == "failed" and run.turn_count == 0
        assert await transcript(stores) == [("user", "question")]
