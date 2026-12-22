"""Cancellation follows stored lineage, not the worker that spawned a child."""

from typing import cast
from unittest.mock import AsyncMock, Mock

import pytest
from temporalio.client import Client
from temporalio.service import RPCError, RPCStatusCode

from actant.llm.messages import Message, ToolCall, ToolCallFunction
from actant.runtime import AgentRuntime
from actant.runtime.stores import RuntimeStores
from actant.runtime.temporal.activities.threads import ThreadActivities
from actant.runtime.temporal.types import ApplyThreadCancellationInput
from actant.runtime.temporal.workflow import AgentThreadWorkflow
from actant.runtime.types.threads import RunStatus, ThreadStatus
from actant.tools.calls import ToolCallRecord, ToolCallStatus


@pytest.mark.parametrize("cleanup", [False, True])
async def test_cancellation_reaches_descendants_on_a_fresh_runtime(
    stores: RuntimeStores, cleanup: bool
) -> None:
    for name, parent, running in [
        ("root", None, True),
        ("child", "root", True),
        ("finished", "root", False),
        ("grandchild", "finished", True),
        ("unrelated", None, True),
    ]:
        await stores.threads.get_or_create(name, name, parent_thread_id=parent)
        await stores.runs.create(name, name, run_id=f"{name}-run", max_turns=5)
        if not running:
            await stores.runs.finish(f"{name}-run", RunStatus.IDLE)
    handles = {name: Mock(signal=AsyncMock()) for name in ["root", "child", "grandchild"]}
    # A closed parent must not hide its still-running children.
    handles["root"].signal.side_effect = RPCError("closed", RPCStatusCode.NOT_FOUND, b"")
    client = Mock()
    runtime = AgentRuntime(client=cast(Client, client), stores=stores)
    client.get_workflow_handle.side_effect = lambda wid: handles[wid.rsplit("-", 1)[-1]]
    if cleanup:
        await ThreadActivities(runtime._context).apply_thread_cancellation(
            ApplyThreadCancellationInput(agent_id="root", thread_id="root")
        )
    else:
        await runtime.cancel_thread("root", "root")
    for name in ("child", "grandchild"):
        handles[name].signal.assert_awaited_once_with(AgentThreadWorkflow.cancel, f"{name}-run")
        assert (await stores.runs.get(f"{name}-run")).status is RunStatus.CANCELLED
    assert (await stores.threads.get("finished", "finished")).status == ThreadStatus.IDLE
    assert (await stores.threads.get("unrelated", "unrelated")).status == ThreadStatus.ACTIVE


async def test_cancelling_a_closed_thread_records_it_cancelled_with_its_calls_closed(
    stores: RuntimeStores,
) -> None:
    await stores.runs.create("a", "t", run_id="r", max_turns=5)
    call = ToolCallRecord(
        id="c",
        group_id="g",
        run_id="r",
        agent_id="a",
        thread_id="t",
        turn_id="turn",
        turn_index=1,
        name="ask",
        args={},
        status=ToolCallStatus.WAITING,
    )
    assistant = Message(
        role="assistant",
        content="asking",
        tool_calls=[ToolCall(id="c", function=ToolCallFunction(name="ask", arguments="{}"))],
    )
    await stores.runs.save_turn("r", "turn", assistant, [call])
    client = Mock()
    client.get_workflow_handle.return_value = Mock(
        signal=AsyncMock(side_effect=RPCError("closed", RPCStatusCode.NOT_FOUND, b""))
    )
    runtime = AgentRuntime(client=cast(Client, client), stores=stores)

    await runtime.cancel_thread("a", "t")

    thread = await stores.threads.get("a", "t")
    assert thread.status is ThreadStatus.CANCELLED and thread.active_run_id is None
    assert (await stores.tool_calls.get("c")).status is ToolCallStatus.COMPLETED
    messages = await stores.messages.list_for_thread("a", "t")
    assert [m.tool_call_id for m in messages if m.role == "tool"] == ["c"]
