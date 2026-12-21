from actant.llm.providers.fake import FakeLLM, FakeResponse
from actant.runtime.local import LocalThreadRuntime
from actant.runtime.temporal.types import InboundMessage, ThreadInput
from actant.tools.calls import ToolCallStatus
from test_workflow_cancel_finalization import _ParkTool
from test_workflow_thread import _tool_call
from worker_fixtures import context


async def test_local_approval_is_explicitly_denied(stores):
    call = _tool_call("park")
    llm = FakeLLM([FakeResponse(tool_calls=[call]), FakeResponse(text="ok")])
    runtime = LocalThreadRuntime(context(stores, llm, tools=[_ParkTool()]))
    await runtime.run(ThreadInput("a", "t", 4), [InboundMessage("first")])
    record = await stores.tool_calls.get(call.id)
    assert record.status == ToolCallStatus.BLOCKED
    assert not await stores.tool_calls.get_open_for_thread("a", "t")
    rows = await stores.messages.list_for_thread("a", "t")
    [result] = [m for m in rows if m.role == "tool"]
    assert result.tool_call_id == call.id and "Human approval" in str(result.content)
