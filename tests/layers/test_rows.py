"""Layer 1, the rows. Each write is whole, and writers that meet on one thread leave the state
one of their orders would have left. No agent, no Temporal."""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable

import pytest

from actant.core import JSONObject
from actant.infra.blocks import Block, TextBlock
from actant.llm.messages import Message, ToolCall, ToolCallFunction
from actant.runtime.exceptions import MessageConflict
from actant.runtime.interfaces.stores import RunClosedError
from actant.runtime.stores import RuntimeStores
from actant.runtime.types.threads import RunStatus, StoredTurn, ThreadLinks, ThreadStatus
from actant.tools.calls import TERMINAL, ToolCallRecord, ToolCallStatus

A, T = "a", "t"


def record(id: str, run: str = "r", thread: str = T) -> ToolCallRecord:
    return ToolCallRecord(
        id=id,
        group_id=f"g-{run}",
        run_id=run,
        agent_id=A,
        thread_id=thread,
        turn_id="n",
        turn_index=1,
        name="x",
        args={},
    )


def asking(*ids: str) -> Message:
    function = ToolCallFunction(name="x", arguments="{}")
    return Message(role="assistant", tool_calls=[ToolCall(id=id, function=function) for id in ids])


async def opened(stores: RuntimeStores, *calls: str) -> None:
    """Run ``r`` open on the thread, having asked for ``calls``."""
    await stores.runs.create(A, T, run_id="r", max_turns=5)
    if calls:
        await stores.runs.save_turn("r", "n", asking(*calls), [record(c) for c in calls])


async def unanswered(stores: RuntimeStores) -> set[str]:
    messages = await stores.messages.list_for_thread(A, T)
    asked = {call.id for m in messages for call in m.tool_calls or []}
    return asked - {m.tool_call_id for m in messages if m.role == "tool"}


# --- a tool group: one row for each call, and nothing shared between them


async def test_each_call_of_a_group_ends_on_its_own_row(stores: RuntimeStores) -> None:
    await opened(stores, "c1", "c2", "c3")
    done, failed = ToolCallStatus.COMPLETED, ToolCallStatus.FAILED
    await asyncio.gather(
        stores.tool_calls.update_status("c1", done, result={"v": 1}),
        stores.tool_calls.update_status("c2", failed, result={"v": 2}),
        stores.tool_calls.update_status("c3", done, result={"v": 3}),
    )
    group = await stores.tool_calls.get_group("g-r")
    assert [(c.id, c.status, c.result) for c in group] == [
        ("c1", done, {"v": 1}),
        ("c2", failed, {"v": 2}),
        ("c3", done, {"v": 3}),
    ]


async def test_two_attempts_at_one_call_leave_the_first_result(stores: RuntimeStores) -> None:
    await opened(stores, "c")
    done = ToolCallStatus.COMPLETED
    won = await asyncio.gather(
        *(stores.tool_calls.update_status("c", done, result={"v": v}) for v in range(4))
    )
    assert won.count(True) == 1
    assert (await stores.tool_calls.get("c")).result == {"v": won.index(True)}


async def test_a_waiting_call_says_what_it_waits_for_whatever_becomes_of_it(
    stores: RuntimeStores,
) -> None:
    await opened(stores, "c")
    request: JSONObject = {"kind": "approval"}
    waiting, done = ToolCallStatus.WAITING, ToolCallStatus.COMPLETED
    await stores.tool_calls.update_status("c", waiting, prompt="ok?", wait_request=request)
    await stores.tool_calls.update_status("c", done, result={"v": 1})
    call = await stores.tool_calls.get("c")
    assert (call.prompt, call.wait_request, call.result) == ("ok?", request, {"v": 1})


async def test_calls_are_found_by_group_run_and_thread(stores: RuntimeStores) -> None:
    await opened(stores, *(f"c{n}" for n in range(6)))
    for n, status in enumerate(list(ToolCallStatus)[:6]):
        await stores.tool_calls.update_status(f"c{n}", status)
    await stores.runs.create(A, "u", run_id="s", max_turns=5)
    await stores.runs.save_turn("s", "n", asking("other"), [record("other", "s", "u")])
    mine = {f"c{n}" for n in range(6)}
    assert {c.id for c in await stores.tool_calls.get_group("g-r")} == mine
    assert {c.id for c in await stores.tool_calls.get_by_run("r")} == mine
    still_open = await stores.tool_calls.get_open_for_thread(A, T)
    assert {c.status for c in still_open} == set(ToolCallStatus) - TERMINAL


async def test_two_threads_may_be_given_one_call_id(stores: RuntimeStores) -> None:
    await opened(stores)
    await stores.runs.create(A, "u", run_id="s", max_turns=5)
    await asyncio.gather(
        stores.runs.save_turn("r", "n", asking("call_0"), [record("call_0")]),
        stores.runs.save_turn("s", "n", asking("call_0"), [record("call_0", "s", "u")]),
    )
    for run in ("r", "s"):
        assert len(await stores.tool_calls.get_by_run(run)) == 1


# --- a run: its end closes everything it opened, whoever ends it


@pytest.mark.parametrize("end", ["finish", "cancel"])
async def test_the_end_of_a_run_answers_every_call(stores: RuntimeStores, end: str) -> None:
    await opened(stores, "c1", "c2")
    await stores.tool_calls.update_status("c1", ToolCallStatus.COMPLETED, result={"v": 1})
    if end == "finish":
        await stores.runs.finish("r", RunStatus.FAILED)
    else:
        await stores.threads.cancel(A, T)
    assert await unanswered(stores) == set()
    assert all(c.status in TERMINAL for c in await stores.tool_calls.get_by_run("r"))
    assert (await stores.tool_calls.get("c1")).result == {"v": 1}
    assert (await stores.threads.get(A, T)).active_run_id is None


async def test_a_turn_and_the_end_of_its_run_never_leave_half_of_each(
    stores: RuntimeStores,
) -> None:
    for n in range(8):
        run = f"r{n}"
        await stores.runs.create(A, T, run_id=run, max_turns=5)
        turn = stores.runs.save_turn(run, f"n{n}", asking(f"c{n}"), [record(f"c{n}", run)])
        saved, _ = await asyncio.gather(turn, stores.threads.cancel(A, T), return_exceptions=True)
        kept = isinstance(saved, StoredTurn)
        assert kept or isinstance(saved, RunClosedError)
        assert len(await stores.tool_calls.get_by_run(run)) == kept
        assert await unanswered(stores) == set()


@pytest.mark.parametrize(
    ("ended", "thread"),
    [
        (RunStatus.IDLE, ThreadStatus.IDLE),
        (RunStatus.EXHAUSTED, ThreadStatus.IDLE),
        (RunStatus.FAILED, ThreadStatus.FAILED),
        (RunStatus.CANCELLED, ThreadStatus.CANCELLED),
    ],
)
async def test_the_first_end_of_a_run_stands_and_is_its_threads(
    stores: RuntimeStores, ended: RunStatus, thread: ThreadStatus
) -> None:
    await opened(stores)
    for status, reason in ((ended, "first"), (RunStatus.IDLE, "late")):
        run = await stores.runs.finish("r", status, stop_reason=reason)
        assert run is not None and (run.status, run.stop_reason) == (ended, "first")
    assert (await stores.threads.get(A, T)).status is thread
    assert await stores.runs.finish("never opened", RunStatus.IDLE) is None


@pytest.mark.parametrize("runs_again", [False, True])
async def test_nothing_is_added_to_a_run_that_ended(
    stores: RuntimeStores, runs_again: bool
) -> None:
    await opened(stores)
    await stores.threads.cancel(A, T)
    if runs_again:
        await stores.runs.create(A, T, run_id="r2", max_turns=5)
    await stores.messages.enqueue(A, T, "for the next run")
    with pytest.raises(RunClosedError):
        await stores.runs.save_turn("r", "n", asking("c"), [record("c")])
    with pytest.raises(RunClosedError):
        await stores.messages.take(await stores.messages.queued(A, T), run_id="r", turn_id="n")
    assert await stores.messages.list_for_thread(A, T) == []
    assert (await stores.threads.get(A, T)).active_run_id == ("r2" if runs_again else None)


async def test_a_turn_saved_by_several_attempts_is_stored_once(stores: RuntimeStores) -> None:
    await opened(stores)
    answer = Message(role="assistant", content="hi")
    reminder = Message(role="user", content="finish", tag="reminder")
    assert not await stores.messages.tagged("r", "reminder")
    saved = await asyncio.gather(
        *(stores.runs.save_turn("r", "n", answer, [], reminder=reminder) for _ in range(4))
    )
    assert saved.count(None) == 3
    roles = [m.role for m in await stores.messages.list_for_thread(A, T)]
    assert await stores.messages.tagged("r", "reminder")
    assert roles == ["assistant", "user"] and (await stores.runs.get("r")).turn_count == 1


async def test_a_run_opened_again_is_the_same_run(stores: RuntimeStores) -> None:
    await opened(stores, "c")
    again = await stores.runs.create(A, T, run_id="r", max_turns=9)
    assert (again.max_turns, again.turn_count, again.status) == (5, 1, RunStatus.ACTIVE)


async def test_a_cancel_before_the_run_opens_starts_nothing(stores: RuntimeStores) -> None:
    await stores.messages.enqueue(A, T, "never mind")
    assert await stores.threads.cancel(A, T) is None
    assert not await stores.runs.wanted(A, T, "r")
    assert await stores.runs.create_for_queued(A, T, run_id="r", max_turns=5) is None
    assert [m.content for m in await stores.messages.list_for_thread(A, T)] == ["never mind"]


async def test_threads_and_their_runs_are_listed_newest_first(stores: RuntimeStores) -> None:
    for thread in (T, "u"):
        await stores.runs.create(A, thread, run_id=f"{thread}1", max_turns=5)
    assert [t.id for t in await stores.threads.list_for_agent(A)] == ["u", T]
    await stores.runs.save_turn("t1", "n", Message(role="assistant", content="hi"), [])
    assert [t.id for t in await stores.threads.list_for_agent(A)] == [T, "u"]
    await stores.runs.create(A, T, run_id="t2", max_turns=5)
    assert [r.id for r in await stores.runs.list_for_thread(A, T)] == ["t2", "t1"]


# --- a message: stored once, read once, in the order it was read


async def test_one_key_is_one_message_on_its_thread_even_after_it_was_read(
    stores: RuntimeStores,
) -> None:
    messages = stores.messages
    await asyncio.gather(*(messages.enqueue(A, T, "hi", key="k") for _ in range(4)))
    assert [m.content for m in await messages.queued(A, T)] == ["hi"]
    await stores.runs.create(A, T, run_id="r", max_turns=5)
    await messages.take(await messages.queued(A, T), run_id="r", turn_id="n")
    await messages.enqueue(A, T, "hi", key="k")
    with pytest.raises(MessageConflict):
        await messages.enqueue(A, T, "changed", key="k")
    with pytest.raises(MessageConflict):
        await messages.enqueue(A, T, "hi", tag="changed", key="k")
    await messages.enqueue(A, "u", "hi", key="k")
    assert await messages.queued(A, T) == [] and len(await messages.queued(A, "u")) == 1


@pytest.mark.parametrize(
    ("content", "changed"),
    [
        ("a\x00b", "ab"),
        ([TextBlock(text="a\x00b")], [TextBlock(text="ab")]),
        ([], ""),
    ],
)
async def test_a_retry_matches_the_input_as_stored(
    stores: RuntimeStores, content: str | list[Block], changed: str | list[Block]
) -> None:
    for _ in range(2):
        await stores.messages.enqueue(A, T, content, tag="same", key="k")
    with pytest.raises(MessageConflict):
        await stores.messages.enqueue(A, T, changed, tag="same", key="k")
    assert len(await stores.messages.queued(A, T)) == 1


async def test_a_message_is_in_no_transcript_until_it_is_read_and_is_read_once(
    stores: RuntimeStores,
) -> None:
    messages = stores.messages
    await messages.enqueue(A, T, "one")
    await messages.enqueue(A, T, "two")
    assert await messages.list_for_thread(A, T) == await messages.list_for_model(A, T) == []
    await stores.runs.create(A, T, run_id="r", max_turns=5)
    queued = await messages.queued(A, T)
    await messages.take(queued, run_id="r", turn_id="n1")
    await messages.take(queued, run_id="r", turn_id="n2")  # a turn run again
    assert [m.content for m in await messages.list_for_turn(A, T, "n1")] == ["one", "two"]
    assert await messages.list_for_turn(A, T, "n2") == []


async def test_a_message_joins_the_transcript_where_it_was_read(stores: RuntimeStores) -> None:
    await opened(stores, "c")
    await stores.messages.enqueue(A, T, "sent while the tool ran")
    await stores.messages.append_tool_result(A, T, "n", "c", "x", {"v": 1})
    await stores.messages.take(await stores.messages.queued(A, T), run_id="r", turn_id="n2")
    assert [m.role for m in await stores.messages.list_for_thread(A, T)] == [
        "assistant",
        "tool",
        "user",
    ]


# --- a child: started before its parent's cancel, and seen by it, or not at all


async def test_a_cancelled_run_starts_no_child_even_when_the_thread_runs_again(
    stores: RuntimeStores,
) -> None:
    def child(id: str, run: str) -> Awaitable[bool]:
        links = ThreadLinks(parent_thread_id="p", parent_run_id=run)
        return stores.messages.enqueue(A, id, "go", links=links)

    await stores.runs.create(A, "p", run_id="p1", max_turns=5)
    await child("early", "p1")
    await stores.threads.cancel(A, "p")
    await stores.runs.create(A, "p", run_id="p2", max_turns=5)
    for id in ("late", "early"):  # sent by a tool of p1, still stopping
        with pytest.raises(RunClosedError):
            await child(id, "p1")
    await child("next", "p2")
    assert {c.id for c in await stores.threads.list_children("p")} == {"early", "next"}
    assert len(await stores.messages.queued(A, "early")) == 1


async def test_a_message_is_owed_a_run_until_one_is_opened_for_it(stores: RuntimeStores) -> None:
    async def opened_for(run: str) -> bool:
        opened = await stores.runs.create_for_queued(A, T, run_id=run, max_turns=5)
        return opened is not None and opened.id == run

    await stores.messages.enqueue(A, T, "one")
    assert await opened_for("r1") and not await opened_for("r2")
    await stores.messages.enqueue(A, T, "two")  # while r1 is open, and r1 never reads it
    await stores.runs.finish("r1", RunStatus.FAILED)
    assert [m.content for m in await stores.messages.queued(A, T)] == ["two"]
    assert await opened_for("r3")


async def test_a_persons_first_answer_stands(stores: RuntimeStores) -> None:
    await opened(stores, "c")
    await stores.tool_calls.answer("c", {"approved": True})  # nothing was asked yet
    await stores.tool_calls.update_status("c", ToolCallStatus.WAITING)
    await stores.tool_calls.answer("c", {"approved": False})
    await stores.tool_calls.answer("c", {"approved": True})
    assert (await stores.tool_calls.get("c")).resolution == {"approved": False}


async def test_an_unread_message_and_an_unsettled_run_are_owed_to_their_own_queue(
    stores: RuntimeStores,
) -> None:
    async def owed(queue: str = "q", older_than_s: float = 0) -> list[str]:
        found = await stores.threads.unattended(queue, older_than_s=older_than_s)
        return [thread.id for thread in found]

    assert await owed() == []
    await stores.messages.enqueue(A, T, "hi", links=ThreadLinks(task_queue="q"))
    assert await owed() == [T] and await owed("other") == await owed(older_than_s=60) == []
    await opened(stores)
    await stores.runs.finish("r", RunStatus.FAILED)
    assert await owed() == [T] and [r.id for r in await stores.runs.unsettled(A, T)] == ["r"]
    await stores.runs.settle("r")  # and it never read the message: that is not owed again
    assert await owed() == await stores.runs.unsettled(A, T) == []


async def test_two_runs_are_never_open_on_one_thread(stores: RuntimeStores) -> None:
    await opened(stores)
    await asyncio.gather(
        *(stores.runs.create(A, T, run_id=r, max_turns=5) for r in ("s", "u")),
        return_exceptions=True,
    )
    runs = await stores.runs.list_for_thread(A, T)
    assert [run.status for run in runs].count(RunStatus.ACTIVE) == 1


async def test_a_cancel_between_runs_still_cancels_the_thread(stores: RuntimeStores) -> None:
    await opened(stores)
    await stores.runs.finish("r", RunStatus.IDLE)
    assert await stores.threads.cancel(A, T) is None
    assert (await stores.threads.get(A, T)).status is ThreadStatus.CANCELLED
    # so a child's late result starts nothing
    assert not await stores.messages.enqueue(A, T, "result", wake_cancelled=False)


async def test_a_child_belongs_to_the_run_that_last_sent_it_work(stores: RuntimeStores) -> None:
    for run in ("r1", "r2"):
        await stores.runs.create(A, T, run_id=run, max_turns=5)
        for child in ("both", run):
            links = ThreadLinks(None, T, run, parent_tool_call_id=f"call of {run}")
            await stores.messages.enqueue(A, child, "work", links=links)
        await stores.runs.finish(run, RunStatus.IDLE)
    of = {run: await stores.threads.list_children(T, run) for run in ("r1", "r2", None)}
    names = {run: {child.id for child in children} for run, children in of.items()}
    assert (await stores.threads.get(A, "both")).parent_tool_call_id == "call of r2"
    assert names == {"r1": {"r1"}, "r2": {"both", "r2"}, None: {"both", "r1", "r2"}}


async def test_an_answer_no_workflow_took_is_owed(stores: RuntimeStores) -> None:
    await stores.threads.get_or_create(A, T, ThreadLinks(task_queue="q"))
    await opened(stores, "c")

    async def owed() -> bool:
        return bool(await stores.threads.unattended("q", older_than_s=3600))

    await stores.tool_calls.update_status("c", ToolCallStatus.WAITING)
    assert not await owed()
    await stores.tool_calls.answer("c", {"approved": True})
    assert await owed()
    await stores.tool_calls.update_status("c", ToolCallStatus.COMPLETED, result={})
    assert not await owed()
