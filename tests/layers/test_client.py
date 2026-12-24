"""Layer 4, the calls an app makes. Each writes its rows first and signals after, so one that
raised can be made again. Real rows; Temporal is a stand-in that can be made to fail."""

from __future__ import annotations

import asyncio
from unittest.mock import AsyncMock, Mock

import pytest
from temporalio.exceptions import WorkflowAlreadyStartedError
from temporalio.service import RPCError, RPCStatusCode

from actant.infra.sandbox.access import SandboxAccess
from actant.llm.messages import Message, ToolCall, ToolCallFunction
from actant.runtime import AgentRuntime
from actant.runtime.temporal.activities import ThreadActivities
from actant.runtime.temporal.types import (
    FinalizeRunInput,
    TemporalRuntimeConfig,
    ThreadInput,
)
from actant.runtime.temporal.workflow import AgentThreadWorkflow
from actant.runtime.stores import RuntimeStores
from actant.tools.calls import ToolCallRecord, ToolCallStatus
from actant.runtime.types.threads import RunOutcome, RunStatus, ThreadLinks

A, T = "a", "t"


class _Temporal:
    """Refuses its first ``failures`` requests, and counts those it took."""

    def __init__(
        self, failures: int = 0, status: RPCStatusCode = RPCStatusCode.UNAVAILABLE
    ) -> None:
        self.failures, self.status, self.taken = failures, status, 0
        handle = Mock(signal=AsyncMock(side_effect=self._request))
        self.client = Mock(
            start_workflow=AsyncMock(side_effect=self._request),
            get_workflow_handle=Mock(return_value=handle),
        )

    async def _request(self, *_: object, **__: object) -> None:
        if self.failures:
            self.failures -= 1
            raise RPCError("away", self.status, b"")
        self.taken += 1


async def test_a_send_that_failed_is_made_again_without_a_second_message(
    stores: RuntimeStores,
) -> None:
    temporal = _Temporal(failures=1)
    runtime = AgentRuntime(client=temporal.client, stores=stores)
    with pytest.raises(RPCError):
        await runtime.send_message(A, T, "hi", key="k")
    assert len(await stores.messages.queued(A, T)) == 1  # stored, though the wake failed
    await runtime.send_message(A, T, "hi", key="k")
    assert len(await stores.messages.queued(A, T)) == 1 and temporal.taken == 1


async def test_a_cancel_that_failed_reaches_the_workflow_when_made_again(
    stores: RuntimeStores,
) -> None:
    await stores.runs.create(A, T, run_id="r", max_turns=5)
    temporal = _Temporal(failures=1)
    runtime = AgentRuntime(client=temporal.client, stores=stores)
    with pytest.raises(RPCError):
        await runtime.cancel_thread(A, T)
    assert (await stores.runs.get("r")).status is RunStatus.CANCELLED
    await runtime.cancel_thread(A, T)
    assert temporal.taken == 1


async def test_retrying_stop_leaves_the_next_run_and_its_work_alone(
    stores: RuntimeStores,
) -> None:
    temporal = _Temporal(failures=1)
    runtime = AgentRuntime(client=temporal.client, stores=stores)
    await stores.runs.create(A, T, run_id="first", max_turns=5)
    with pytest.raises(RPCError):
        await runtime.cancel_thread(A, T, run_id="first")
    assert (await stores.runs.get("first")).status is RunStatus.CANCELLED

    await stores.messages.enqueue(A, T, "next")
    await runtime.cancel_thread(A, T, run_id="first")
    await stores.runs.create_for_queued(A, T, run_id="second", max_turns=5)
    await stores.messages.enqueue(A, "child", "work", links=ThreadLinks(None, T, "second"))
    await runtime.cancel_thread(A, T, run_id="first")
    assert (await stores.runs.get("second")).status is RunStatus.ACTIVE
    assert await stores.messages.queued(A, T) and await stores.messages.queued(A, "child")
    signal = temporal.client.get_workflow_handle.return_value.signal
    assert [call.args[1] for call in signal.await_args_list] == ["first"] * 3


async def test_a_child_that_could_not_be_reached_does_not_spare_its_siblings(
    stores: RuntimeStores,
) -> None:
    for id in ("c1", "c2"):
        await stores.threads.get_or_create(A, id, ThreadLinks(parent_thread_id=T))
        await stores.runs.create(A, id, run_id=f"r-{id}", max_turns=5)
    await stores.threads.get_or_create(A, T)
    runtime = AgentRuntime(client=_Temporal(failures=1).client, stores=stores)
    with pytest.raises(RPCError):
        await runtime.cancel_thread(A, T)
    for id in ("c1", "c2"):
        assert (await stores.runs.get(f"r-{id}")).status is RunStatus.CANCELLED


def test_two_threads_never_share_a_workflow(stores: RuntimeStores) -> None:
    runtime = AgentRuntime(client=Mock(), stores=stores)
    assert runtime.workflow_id("a-b", "c") != runtime.workflow_id("a", "b-c")


async def test_an_answer_that_failed_is_kept_and_reaches_the_workflow_when_given_again(
    stores: RuntimeStores,
) -> None:
    await stores.tool_calls.save(
        ToolCallRecord("c", "g", "r", A, T, "n", 1, "x", {}, status=ToolCallStatus.WAITING)
    )
    temporal = _Temporal(failures=1)
    runtime = AgentRuntime(client=temporal.client, stores=stores)
    with pytest.raises(RPCError):
        await runtime.resolve_tool_call(A, T, "c", approved=True)
    await runtime.resolve_tool_call(A, T, "c", approved=False)
    resolution = (await stores.tool_calls.get("c")).resolution
    assert temporal.taken == 1 and resolution is not None and resolution["approved"] is True


async def test_a_thread_spawned_twice_has_one_brief_and_keeps_its_first_links(
    stores: RuntimeStores,
) -> None:
    runtime = AgentRuntime(client=_Temporal().client, stores=stores)
    chair = SandboxAccess("chair", writable=["objects/chair"])
    for access in (chair, SandboxAccess("table")):
        await runtime.spawn(A, T, "brief", parent_thread_id="p", sandbox_access=access)
    assert [m.content for m in await stores.messages.queued(A, T)] == ["brief"]
    thread = await stores.threads.get(A, T)
    assert thread.parent_thread_id == "p" and thread.sandbox_access == chair


@pytest.mark.parametrize("ended", [RunStatus.IDLE, RunStatus.CANCELLED])
async def test_a_subagents_result_does_not_restart_a_cancelled_thread(
    stores: RuntimeStores, ended: RunStatus
) -> None:
    temporal = _Temporal()
    await stores.runs.create(A, T, run_id="r", max_turns=5)
    await stores.runs.finish("r", ended)
    runtime = AgentRuntime(client=temporal.client, stores=stores)
    await runtime.send_message(A, T, "result", wake_cancelled=False)
    queued = len(await stores.messages.queued(A, T))
    read = len(await stores.messages.list_for_thread(A, T))
    cancelled = ended is RunStatus.CANCELLED
    assert (temporal.taken, queued, read) == ((0, 0, 1) if cancelled else (1, 1, 0))


@pytest.mark.parametrize("by", ["client", "workflow"])
async def test_a_cancel_reaches_every_descendant_and_no_one_else(
    stores: RuntimeStores, by: str
) -> None:
    family = {"root": None, "child": "root", "finished": "root", "grandchild": "finished"}
    for id, parent in {**family, "unrelated": None}.items():
        links = ThreadLinks(parent_thread_id=parent, parent_run_id=parent)
        await stores.threads.get_or_create(id, id, links)
        await stores.runs.create(id, id, run_id=id, max_turns=5)
    await stores.runs.finish("finished", RunStatus.IDLE)
    temporal = _Temporal()
    runtime = AgentRuntime(client=temporal.client, stores=stores)
    if by == "client":
        await runtime.cancel_thread("root", "root")
    else:
        await ThreadActivities(runtime._context).apply_thread_cancellation(
            FinalizeRunInput("root", "root", "root", RunOutcome.CANCELLED, 0)
        )
    ended = {id for id in family if (await stores.runs.get(id)).status is RunStatus.CANCELLED}
    stopped = {"child", "grandchild"} | ({"root"} if by == "client" else set())
    assert ended == stopped and temporal.taken == len(stopped)
    assert (await stores.runs.get("unrelated")).status is RunStatus.ACTIVE


async def test_a_cancel_of_a_thread_whose_workflow_has_closed_is_no_error(
    stores: RuntimeStores,
) -> None:
    await stores.runs.create(A, T, run_id="r", max_turns=5)
    temporal = _Temporal(failures=1, status=RPCStatusCode.NOT_FOUND)
    await AgentRuntime(client=temporal.client, stores=stores).cancel_thread(A, T)
    assert (await stores.runs.get("r")).status is RunStatus.CANCELLED


async def test_one_scan_sees_to_every_thread_owed_something(stores: RuntimeStores) -> None:
    """One whose sender stopped, one the app could not start, and one that missed its cancel."""
    config = TemporalRuntimeConfig(task_queue="q", attend_every_s=0.05)
    links = ThreadLinks(task_queue="q")
    await stores.messages.enqueue(A, "cannot start", "hi", links=links)
    await stores.messages.enqueue(A, "unread", "hi", links=links)
    await stores.threads.get_or_create(A, "missed", links)
    await stores.runs.create(A, "missed", run_id="r", max_turns=5)
    await stores.threads.cancel(A, "missed")
    started: set[str] = set()

    async def start(_: object, thread: ThreadInput, **__: object) -> None:
        if thread.thread_id == "cannot start":
            raise RPCError("away", RPCStatusCode.UNAVAILABLE, b"")
        if thread.thread_id == "missed":
            raise WorkflowAlreadyStartedError("w", "t")
        started.add(thread.thread_id)

    temporal = _Temporal()
    temporal.client.start_workflow.side_effect = start
    scan = asyncio.create_task(
        AgentRuntime(client=temporal.client, stores=stores, config=config)._attend()
    )
    async with asyncio.timeout(10):
        while not (started and temporal.taken):
            await asyncio.sleep(0.02)
    scan.cancel()
    assert started == {"unread"}
    signalled = temporal.client.get_workflow_handle.return_value.signal
    signalled.assert_awaited_with(AgentThreadWorkflow.cancel, "r")


async def test_a_late_clean_up_leaves_the_newer_runs_work_alone(stores: RuntimeStores) -> None:
    sandboxes = AsyncMock()
    runtime = AgentRuntime(client=_Temporal().client, stores=stores, sandboxes=sandboxes)
    clean_up = ThreadActivities(runtime._context).apply_thread_cancellation
    for run in ("r1", "r2"):
        await stores.runs.create(A, T, run_id=run, max_turns=5)
        links = ThreadLinks(parent_thread_id=T, parent_run_id=run)
        await stores.threads.get_or_create(A, f"child of {run}", links)
        await stores.runs.create(A, f"child of {run}", run_id=f"c-{run}", max_turns=5)
        await stores.runs.finish(run, RunStatus.CANCELLED)
    await clean_up(FinalizeRunInput(A, T, "r1", RunOutcome.CANCELLED, 0))
    assert (await stores.runs.get("c-r1")).status is RunStatus.CANCELLED
    assert (await stores.runs.get("c-r2")).status is RunStatus.ACTIVE
    sandboxes.close.assert_not_awaited()
    await clean_up(FinalizeRunInput(A, T, "r2", RunOutcome.CANCELLED, 0))
    sandboxes.close.assert_awaited_once_with(T)


async def test_a_cancel_leaves_a_sandbox_a_subagent_still_works_in(stores: RuntimeStores) -> None:
    sandboxes = AsyncMock()
    runtime = AgentRuntime(client=_Temporal().client, stores=stores, sandboxes=sandboxes)
    await stores.runs.create(A, T, run_id="r1", max_turns=5)
    links = ThreadLinks(parent_thread_id=T, parent_run_id="r1", sandbox_id=T)
    await stores.threads.get_or_create(A, "child", links)
    await stores.runs.finish("r1", RunStatus.IDLE)
    await stores.runs.create(A, T, run_id="r2", max_turns=5)
    await stores.runs.create(A, "child", run_id="c", max_turns=5)
    await stores.runs.finish("r2", RunStatus.CANCELLED)
    cancelled = FinalizeRunInput(A, T, "r2", RunOutcome.CANCELLED, 0)
    await ThreadActivities(runtime._context).apply_thread_cancellation(cancelled)
    sandboxes.close.assert_not_awaited()


async def test_an_answer_whose_signal_was_lost_is_signalled_again(stores: RuntimeStores) -> None:
    await stores.runs.create(A, T, run_id="r", max_turns=5)
    record = ToolCallRecord("c", "g", "r", A, T, "n", 1, "x", {})
    asked = Message(
        role="assistant", tool_calls=[ToolCall("c", ToolCallFunction(name="x", arguments="{}"))]
    )
    await stores.runs.save_turn("r", "n", asked, [record])
    await stores.tool_calls.update_status("c", ToolCallStatus.WAITING)
    temporal = _Temporal(failures=1)
    runtime = AgentRuntime(client=temporal.client, stores=stores)
    with pytest.raises(RPCError):
        await runtime.resolve_tool_call(A, T, "c", approved=True)
    temporal.client.start_workflow.side_effect = WorkflowAlreadyStartedError("w", "t")
    await runtime._attend_to(await stores.threads.get(A, T))
    signalled = temporal.client.get_workflow_handle.return_value.signal
    signalled.assert_awaited_with(AgentThreadWorkflow.resolve_tool, "c")
    assert temporal.taken == 1  # the scan's; the first was refused
