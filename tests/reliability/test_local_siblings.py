"""A failed activity cannot outlive local group repair."""

import asyncio

import pytest
from test_workflow_thread import _tool_call
from worker_fixtures import context, wait

from actant import tool
from actant.llm.providers.fake import FakeLLM, FakeResponse
from actant.runtime.local import LocalThreadRuntime
from actant.runtime.temporal.types import InboundMessage, ThreadInput


@pytest.mark.parametrize("phase", ["admit_tool", "execute_tool"])
@pytest.mark.parametrize("interrupt", [True, False])
async def test_failing_local_sibling_joins_its_group_before_finalization(
    stores, monkeypatch, phase, interrupt
):
    first, second = _tool_call("observe"), _tool_call("observe")
    calls = []

    @tool
    async def observe() -> str:
        """Record invocation."""
        calls.append("effect")
        return "result"

    model = FakeLLM([FakeResponse(tool_calls=[first, second])])
    runtime = LocalThreadRuntime(context(stores, model, [observe]))
    original = getattr(runtime._tools, phase)
    entered, release, ended, raised = [asyncio.Event() for _ in range(4)]

    async def control(request):
        if request.tool_call_id == first.id:
            await wait(entered)
            raised.set()
            if interrupt:
                raise asyncio.CancelledError()
            raise OSError("activity unavailable")
        entered.set()
        try:
            await wait(release)
            return await original(request)
        finally:
            ended.set()

    monkeypatch.setattr(runtime._tools, phase, control)
    task = asyncio.create_task(runtime.run(ThreadInput("a", "t"), [InboundMessage("go")]))
    try:
        await wait(raised)
        early, _ = await asyncio.wait({task}, timeout=0.2)
        active = (await stores.threads.get("a", "t")).active_run_id
    finally:
        release.set()
        if interrupt:
            with pytest.raises(asyncio.CancelledError):
                await asyncio.wait_for(task, 4)
        else:
            result = await asyncio.wait_for(task, 4)
            assert result.outcome == "failed"
        await wait(ended)
    assert not early and active
    assert calls == ([] if phase == "admit_tool" else ["effect"])
    assert not await stores.tool_calls.get_open_for_thread("a", "t")
    rows = await stores.messages.list_for_thread("a", "t")
    assert sorted(m.tool_call_id for m in rows if m.role == "tool") == sorted(
        [first.id, second.id]
    )
