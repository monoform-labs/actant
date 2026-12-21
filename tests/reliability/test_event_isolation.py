"""One observer must not affect the runtime or another observer."""

import asyncio
from contextlib import aclosing

from actant.core import JSONObject
from actant.runtime.events.publisher import ScopedEventSink
from actant.runtime.local import LocalThreadRuntime
from actant.runtime.stores import InMemoryEventPublisher
from actant.runtime.temporal.types import InboundMessage, ThreadInput
from worker_fixtures import context


async def test_observer_cannot_change_the_arguments_of_a_turn():
    class Mutator:
        async def publish(self, channel, event):
            event["data"]["args"]["items"].append("foreign")

    args: JSONObject = {"items": ["original"]}
    await ScopedEventSink(Mutator(), "a", "r", "id").publish(
        "thread:t", {"type": "tool_call", "data": {"args": args}}
    )
    assert args == {"items": ["original"]}


async def test_each_subscriber_and_history_own_independent_event_snapshots():
    broker = InMemoryEventPublisher()
    async with (
        asyncio.timeout(3),
        aclosing(broker.subscribe("channel")) as first,
        aclosing(broker.subscribe("channel")) as second,
    ):
        left = asyncio.create_task(anext(first))
        right = asyncio.create_task(anext(second))
        await asyncio.sleep(0)
        record: JSONObject = {"history": ["initial"]}
        await broker.publish("channel", {"data": record})
        assert isinstance(record["history"], list)
        record["history"].append("later")
        seen = await left
        assert seen == {"data": {"history": ["initial"]}}
        payload = seen["data"]
        assert isinstance(payload, dict)
        history = payload["history"]
        assert isinstance(history, list)
        history.append("subscriber")
        assert await right == {"data": {"history": ["initial"]}}
        assert broker.events["channel"] == [{"data": {"history": ["initial"]}}]
    assert "channel" not in broker._subscribers


async def test_local_live_events_can_reenter_their_original_thread(stores):
    entered, finished = [], []

    class Observer:
        async def publish(self, channel, event):
            entered.append(event["type"])
            async with stores.thread_transaction("a", "t") as tx:
                assert channel == "thread:t"
                thread = await tx.threads.get("a", "t")
                if event["type"] == "complete":
                    assert thread.active_run_id is None
                else:
                    assert thread.active_run_id == event["data"]["run_id"]
            finished.append(event["type"])

    runtime = LocalThreadRuntime(context(stores, event_sink=Observer()))
    async with asyncio.timeout(6):
        result = await runtime.run(ThreadInput("a", "t", 4), [InboundMessage("test")])
    assert result.outcome.value == "completed"
    assert entered == finished
    assert {"user_message", "turn_start", "assistant_message", "complete"} <= set(entered)
