"""Thread activity follows a message as it moves from queue to transcript."""

import asyncio

from actant.llm.messages import Message
from actant.runtime.stores import RuntimeStores
from actant.runtime.types.threads import RunStatus, ThreadStatus


async def test_activity_reads_exact_pairs_and_only_incoming_work(stores: RuntimeStores) -> None:
    a, b = ("one", "room"), ("two", "room")
    assert await stores.threads.activity([]) == []
    await stores.threads.get_or_create(*a)
    await stores.messages.enqueue(*b, "other", tag="start")
    [empty] = await stores.threads.activity([a, ("missing", "room")])
    assert not empty.waiting and empty.run is None and empty.messages == []

    await stores.messages.append_user(*a, "plain")
    await stores.messages.append_user(*a, "first", tag="start")
    await stores.messages.append_assistant(*a, "t", Message(role="assistant", content="agent"))
    await stores.messages.enqueue(*a, "second", tag="reply")
    await stores.messages.enqueue(*a, "third")
    [view] = await stores.threads.activity([a])
    assert await stores.messages.inbox(*a) == view.messages
    assert view.waiting and [m.content for m in view.messages] == ["first", "second", "third"]
    await stores.runs.create(*a, run_id="active", max_turns=5)
    queued = await stores.messages.queued(*a)
    await stores.messages.take(queued, run_id="active", turn_id="next")
    await stores.runs.finish("active", RunStatus.IDLE)
    await stores.runs.create(*a, run_id="again", max_turns=5)
    await stores.threads.cancel(*a)
    second, done = await stores.threads.activity([b, a])
    assert second.actor.agent_id == "two" and second.waiting
    assert done.actor.status is ThreadStatus.CANCELLED and not done.waiting
    assert done.run and done.run.id == "again" and done.run.status is RunStatus.CANCELLED
    assert await stores.messages.inbox(*a) == done.messages
    assert [m.content for m in done.messages] == ["first", "second"]


async def test_taking_a_message_never_loses_or_duplicates_it(stores: RuntimeStores) -> None:
    key = ("agent", "child")
    await stores.messages.enqueue(*key, "launch", tag="start")
    await stores.runs.create(*key, run_id="run", max_turns=5)
    queued = await stores.messages.queued(*key)

    async def read() -> None:
        [view] = await stores.threads.activity([key])
        assert [m.id for m in view.messages] == [queued[0].id]
        assert view.run and view.run.id == "run"
        assert [m.id for m in await stores.messages.inbox(*key)] == [queued[0].id]

    await asyncio.gather(read(), stores.messages.take(queued, run_id="run", turn_id="t"), read())
    [taken] = await stores.threads.activity([key])
    assert not taken.waiting and taken.messages[0].id == queued[0].id
