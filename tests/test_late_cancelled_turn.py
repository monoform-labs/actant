"""A run's end and its last turn never interleave, and a cancel stops one run only."""

from __future__ import annotations

import asyncio

import pytest

from actant.llm.messages import Message
from actant.llm.providers.fake import FakeLLM, FakeResponse
from actant.llm.providers.openai import OpenAIProvider
from actant.runtime import AgentRuntime
from actant.runtime.interfaces.stores import RunClosedError
from actant.runtime.stores import RuntimeStores
from actant.runtime.temporal.activities.context import ActivityContext
from actant.runtime.temporal.types import ActivityTimeouts, TemporalRuntimeConfig
from actant.runtime.types.threads import RunStatus, ThreadStatus
from actant.tools import tool
from actant.tools.calls import ToolCallRecord
from runtime_fixtures import Host, static_agents
from test_workflow_thread import _AGENT, _THREAD, _agent, _tool_call


def _asking(run_id: str, turn_id: str) -> tuple[Message, list[ToolCallRecord]]:
    call = _tool_call("echo")
    record = ToolCallRecord(
        id=call.id,
        group_id=turn_id,
        run_id=run_id,
        agent_id=_AGENT,
        thread_id=_THREAD,
        turn_id=turn_id,
        turn_index=1,
        name="echo",
        args={},
    )
    return Message(role="assistant", content="", tool_calls=[call]), [record]


async def _assert_every_call_is_answered(stores: RuntimeStores) -> None:
    wire = OpenAIProvider.convert_messages(await stores.messages.list_for_thread(_AGENT, _THREAD))
    calls = {item["call_id"] for item in wire if item["type"] == "function_call"}
    outputs = {item["call_id"] for item in wire if item["type"] == "function_call_output"}
    assert calls == outputs


@pytest.mark.parametrize("restarted", [False, True])
async def test_a_turn_that_ends_after_its_run_was_cancelled_stores_nothing(
    stores: RuntimeStores, restarted: bool
) -> None:
    await stores.runs.create(_AGENT, _THREAD, run_id="old", max_turns=5)
    assert await stores.threads.cancel(_AGENT, _THREAD) == "old"
    if restarted:
        await stores.runs.create(_AGENT, _THREAD, run_id="new", max_turns=5)

    with pytest.raises(RunClosedError):
        await stores.runs.save_turn("old", "turn", *_asking("old", "turn"))
    await stores.messages.enqueue(_AGENT, _THREAD, "for the next run")
    queued = await stores.messages.queued(_AGENT, _THREAD)
    with pytest.raises(RunClosedError):
        await stores.messages.take(queued, run_id="old", turn_id="turn")

    assert await stores.messages.list_for_thread(_AGENT, _THREAD) == []
    assert (await stores.runs.get("old")).status is RunStatus.CANCELLED
    thread = await stores.threads.get(_AGENT, _THREAD)
    assert thread.active_run_id == ("new" if restarted else None)
    assert thread.status is (ThreadStatus.ACTIVE if restarted else ThreadStatus.CANCELLED)


async def test_a_turn_and_a_cancel_at_once_leave_no_unanswered_call(stores: RuntimeStores) -> None:
    for attempt in range(20):
        run_id, turn_id = f"run-{attempt}", f"turn-{attempt}"
        await stores.runs.create(_AGENT, _THREAD, run_id=run_id, max_turns=5)
        saved, cancelled = await asyncio.gather(
            stores.runs.save_turn(run_id, turn_id, *_asking(run_id, turn_id)),
            stores.threads.cancel(_AGENT, _THREAD),
            return_exceptions=True,
        )
        assert cancelled == run_id
        assert saved is True or isinstance(saved, RunClosedError)
        await _assert_every_call_is_answered(stores)


async def test_a_turn_saved_by_two_attempts_is_stored_once(stores: RuntimeStores) -> None:
    await stores.runs.create(_AGENT, _THREAD, run_id="r", max_turns=5)
    answer = Message(role="assistant", content="hi")
    saved = await asyncio.gather(
        *(stores.runs.save_turn("r", "turn", answer, [], reminder="finish") for _ in range(4))
    )
    assert sorted(saved) == [False, False, False, True]
    log = await stores.messages.list_for_thread(_AGENT, _THREAD)
    assert [m.role for m in log] == ["assistant", "user"]
    assert (await stores.runs.get("r")).turn_count == 1


async def test_the_first_end_of_a_run_stands(stores: RuntimeStores) -> None:
    await stores.runs.create(_AGENT, _THREAD, run_id="r", max_turns=5)
    await stores.threads.cancel(_AGENT, _THREAD)
    ended = await stores.runs.finish("r", RunStatus.FAILED, stop_reason="late")
    assert ended is not None and ended.status is RunStatus.CANCELLED and ended.stop_reason is None
    assert await stores.threads.cancel(_AGENT, _THREAD) is None


async def test_a_cancel_before_the_run_opens_starts_nothing(stores: RuntimeStores) -> None:
    await stores.messages.enqueue(_AGENT, _THREAD, "never mind")
    assert await stores.threads.cancel(_AGENT, _THREAD) is None
    run = await stores.runs.create_for_queued(_AGENT, _THREAD, run_id="r", max_turns=5)
    assert run is None and await stores.runs.list_for_thread(_AGENT, _THREAD) == []
    log = await stores.messages.list_for_thread(_AGENT, _THREAD)
    assert [m.content for m in log] == ["never mind"]


@pytest.mark.parametrize("during", ["model", "tool"])
async def test_a_message_sent_after_a_cancel_runs_on_the_same_thread(
    host: Host, during: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The cancel stops the work in flight; the message sent right after it is answered, and a
    second, late cancel of the first run does not touch the run that answers."""
    # Work in flight hears of a cancel at its next heartbeat.
    monkeypatch.setattr("actant.infra.temporal.HEARTBEAT_EVERY_S", 0.2)
    working, stopped = asyncio.Event(), asyncio.Event()

    async def hang() -> None:
        working.set()
        try:
            await asyncio.Event().wait()
        finally:
            stopped.set()

    @tool
    async def slow() -> str:
        """Never returns."""
        await hang()
        return ""

    class Model(FakeLLM):
        async def complete(self, *args, **kwargs):  # type: ignore[no-untyped-def]
            if during == "model" and not working.is_set():
                await hang()
            return await super().complete(*args, **kwargs)

    replies = [FakeResponse(text="answer")]
    if during == "tool":
        replies.insert(0, FakeResponse(tool_calls=[_tool_call("slow")]))
    agent = _agent(Model(replies), tools=[slow])
    queue = await host.serve(
        ActivityContext(stores=host.stores, resolve_agent=static_agents({_AGENT: agent}))
    )
    config = TemporalRuntimeConfig(
        task_queue=queue,
        workflow_id_prefix=queue,
        activity_timeouts=ActivityTimeouts(tool_heartbeat_s=2, turn_heartbeat_s=2),
    )
    runtime = AgentRuntime(client=host.client, stores=host.stores, config=config)

    workflow_id = await runtime.send_message(_AGENT, _THREAD, "first")
    await asyncio.wait_for(working.wait(), 20)
    [first] = await host.stores.runs.list_for_thread(_AGENT, _THREAD)
    await runtime.cancel_thread(_AGENT, _THREAD)
    assert (await host.stores.runs.get(first.id)).status is RunStatus.CANCELLED
    await runtime.send_message(_AGENT, _THREAD, "second")
    await runtime._stop_workflow_run(_AGENT, _THREAD, first.id)

    await asyncio.wait_for(host.client.get_workflow_handle(workflow_id).result(), 30)
    runs = await host.stores.runs.list_for_thread(_AGENT, _THREAD)
    assert [run.status for run in runs] == [RunStatus.IDLE, RunStatus.CANCELLED]
    log = await host.stores.messages.list_for_thread(_AGENT, _THREAD)
    assert [m.content for m in log if m.role == "user"] == ["first", "second"]
    assert log[-1].content == "answer"
    await _assert_every_call_is_answered(host.stores)
    await asyncio.wait_for(stopped.wait(), 20)  # the work itself was stopped, not abandoned
