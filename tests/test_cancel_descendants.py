"""Cancellation follows stored lineage, not the worker that spawned a child."""

from typing import cast
from unittest.mock import AsyncMock, Mock

import pytest
from temporalio.client import Client
from temporalio.service import RPCError, RPCStatusCode

from actant.llm.messages import Message, ToolCall, ToolCallFunction
from actant.runtime import AgentRuntime
from actant.runtime.stores import InMemoryRuntimeStores, RuntimeStores
from actant.runtime.temporal.activities.threads import ThreadActivities
from actant.runtime.temporal.types import ApplyThreadCancellationInput
from actant.runtime.types.threads import RunStatus, ThreadStatus
from actant.tools.calls import ToolCallRecord, ToolCallStatus


@pytest.mark.parametrize("cleanup", [False, True])
async def test_cancellation_reaches_descendants_on_a_fresh_runtime(cleanup: bool) -> None:
    stores = InMemoryRuntimeStores()
    for name, parent, status in [
        ("root", None, ThreadStatus.ACTIVE),
        ("child", "root", ThreadStatus.ACTIVE),
        ("finished", "root", ThreadStatus.IDLE),
        ("grandchild", "finished", ThreadStatus.ACTIVE),
        ("unrelated", None, ThreadStatus.ACTIVE),
    ]:
        thread = await stores.threads.get_or_create(name, name)
        thread.parent_thread_id = parent
        if status == ThreadStatus.ACTIVE:
            thread.active_run_id = name
        thread.status = status
        await stores.threads.update(thread)
    handles = {
        name: Mock(
            run_id=name,
            cancel=AsyncMock(),
            execute_update=AsyncMock(return_value=True),
            describe=AsyncMock(return_value=Mock(run_id=name)),
        )
        for name in ["root", "child", "grandchild"]
    }
    # A closed parent must not hide its still-running children.
    handles["root"].cancel.side_effect = RPCError("closed", RPCStatusCode.NOT_FOUND, b"")
    client = Mock()
    runtime = AgentRuntime(client=cast(Client, client), stores=stores)
    client.get_workflow_handle.side_effect = lambda wid, **kwargs: handles[wid.rsplit("-", 1)[-1]]
    if cleanup:
        await ThreadActivities(runtime._context).apply_thread_cancellation(
            ApplyThreadCancellationInput(agent_id="root", thread_id="root", run_id="root")
        )
    else:
        await runtime.cancel_thread("root", "root")
    handles["child"].cancel.assert_awaited_once()
    handles["grandchild"].cancel.assert_awaited_once()
    assert (await stores.threads.get("finished", "finished")).status == ThreadStatus.IDLE
    assert (await stores.threads.get("unrelated", "unrelated")).status == ThreadStatus.ACTIVE
    children = await stores.threads.list_children("root")
    children[0].parent_thread_id = None
    assert len(await stores.threads.list_children("root")) == 2


async def test_cancelling_a_closed_thread_records_it_cancelled_with_its_calls_closed() -> None:
    stores = InMemoryRuntimeStores()
    thread = await stores.threads.get_or_create("a", "t")
    thread.status = ThreadStatus.ACTIVE
    thread.active_run_id = "r"
    await stores.threads.update(thread)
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
    await stores.messages.append_assistant_with_tool_calls("a", "t", "turn", assistant, [call])
    client = Mock()
    client.get_workflow_handle.return_value = Mock(
        run_id="closed",
        execute_update=AsyncMock(return_value=True),
        describe=AsyncMock(return_value=Mock(run_id="closed")),
        cancel=AsyncMock(side_effect=RPCError("closed", RPCStatusCode.NOT_FOUND, b"")),
    )
    runtime = AgentRuntime(client=cast(Client, client), stores=stores)

    await runtime.cancel_thread("a", "t")

    thread = await stores.threads.get("a", "t")
    assert thread.status is ThreadStatus.CANCELLED and thread.active_run_id is None
    assert (await stores.tool_calls.get("c")).status is ToolCallStatus.COMPLETED
    messages = await stores.messages.list_for_thread("a", "t")
    assert [m.tool_call_id for m in messages if m.role == "tool"] == ["c"]


@pytest.mark.parametrize("change", ["parent", "new_run", "reparent", "opening"])
@pytest.mark.parametrize("worker", [False, True])
async def test_generation_or_lineage_change_after_child_selection_skips_the_rpc(
    runtime_stores: RuntimeStores, monkeypatch: pytest.MonkeyPatch, change: str, worker: bool
) -> None:
    stores = runtime_stores
    for agent, name in [("a", "parent"), ("b", "child")]:
        await stores.runs.create(agent, name, run_id=name, max_turns=3)
        thread = await stores.threads.get_or_create(agent, name)
        thread.status = ThreadStatus.ACTIVE
        thread.active_run_id = name
        if name == "child":
            thread.parent_thread_id = "parent"
            thread.parent_tool_call_id = "opening"
        await stores.threads.update(thread)

    original = stores.threads.list_children
    switched = False

    async def selected(thread_id: str):
        nonlocal switched
        snapshot = await original(thread_id)
        if thread_id == "parent" and not switched:
            switched = True
            if change == "parent":
                await stores.runs.create("a", "parent", run_id="next", max_turns=3)
                await stores.runs.finish("next", RunStatus.IDLE)
                new = await stores.threads.get("a", "parent")
                new.status = ThreadStatus.IDLE
            else:
                new = await stores.threads.get("b", "child")
                if change == "new_run":
                    new.active_run_id = "replacement"
                elif change == "opening":
                    new.parent_tool_call_id = "other-opening"
                else:
                    new.parent_thread_id = "unrelated"
            await stores.threads.update(new)
        return snapshot

    monkeypatch.setattr(stores.threads, "list_children", selected)
    client = Mock()
    handle = client.get_workflow_handle.return_value
    handle.describe = AsyncMock(return_value=Mock(run_id="old"))
    handle.execute_update = AsyncMock(return_value=True)
    handle.cancel = AsyncMock()
    runtime = AgentRuntime(client=client, stores=stores)
    if worker:
        await ThreadActivities(runtime._context).apply_thread_cancellation(
            ApplyThreadCancellationInput("a", "parent", "parent")
        )
    else:
        await runtime.cancel_thread("a", "parent")
    assert switched
    assert handle.cancel.await_count == (0 if worker else 1)
    assert (await stores.threads.get("b", "child")).status == ThreadStatus.ACTIVE
    assert (await stores.runs.get("child")).status == RunStatus.ACTIVE


async def test_cycle_in_persisted_lineage_does_not_cancel_the_root_twice():
    stores = InMemoryRuntimeStores()
    for name, parent in (("first", "second"), ("second", "first")):
        thread = await stores.threads.get_or_create("agent", name)
        thread.status = ThreadStatus.ACTIVE
        thread.active_run_id = name
        thread.parent_thread_id = parent
        await stores.threads.update(thread)
    client = Mock()
    handle = client.get_workflow_handle.return_value
    handle.describe = AsyncMock(return_value=Mock(run_id="execution"))
    handle.execute_update = AsyncMock(return_value=True)
    handle.cancel = AsyncMock()
    await AgentRuntime(client=client, stores=stores).cancel_thread("agent", "first")
    assert handle.cancel.await_count == 2
