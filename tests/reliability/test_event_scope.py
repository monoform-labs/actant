"""Live observations must preserve the identity and data of their originating activity."""

from unittest.mock import AsyncMock

import pytest

from actant.runtime.events.publisher import ScopedEventSink
from actant.runtime.stores import InMemoryRuntimeStores
from actant.runtime.temporal.activities.context import ActivityContext
from actant.runtime.types.threads import AgentThread


def _events(sink):
    context = ActivityContext(stores=InMemoryRuntimeStores(), event_sink=sink)
    return context.events(
        AgentThread(id="t", agent_id="a"), run_id="r", turn_id="turn", turn_index=1
    )


@pytest.mark.parametrize(
    "data",
    [
        {"agent_id": "other"},
        {"run_id": "next"},
        {"turn_id": "later"},
        {"turn_uid": "different"},
        {"turn_index": True},
        {"turn_index": 3},
        {"thread_id": "wrong"},
        {"turn": 4},
    ],
)
async def test_conflicting_activity_identity_is_not_published(data):
    sink = AsyncMock()
    events = _events(sink)
    await events.emit("turn_start", {"turn": 1, **data})
    sink.publish.assert_not_awaited()
    await events.on_turn_start(1, "turn")
    sink.publish.assert_awaited_once()


@pytest.mark.parametrize("channel,thread", [("t", "u"), ("u", "t"), ("u", "u")])
async def test_routing_identity_is_bound_to_the_original_thread(channel, thread):
    sink = AsyncMock()
    events = _events(sink)
    await events.sink.publish(
        f"thread:{channel}", {"thread_id": thread, "type": "stream_reset", "data": {}}
    )
    sink.publish.assert_not_awaited()


async def test_observing_identity_cannot_redirect_future_publications():
    sink = AsyncMock()
    scoped = ScopedEventSink(sink, "a", "r", "turn")
    scoped.identity["agent_id"] = "other"
    await scoped.publish("thread:t", {"type": "text_delta", "data": {"delta": "text"}})
    assert sink.publish.await_args.args[1]["data"]["agent_id"] == "a"


async def test_unscoped_run_cannot_be_invented_by_an_activity_event():
    sink = AsyncMock()
    context = ActivityContext(stores=InMemoryRuntimeStores(), event_sink=sink)
    event = context.events(AgentThread(id="t", agent_id="a"))
    await event.emit("text_delta", {"delta": "text", "run_id": "other"})
    sink.publish.assert_not_awaited()


async def test_result_cannot_name_a_different_call():
    sink = AsyncMock()
    await _events(sink).emit(
        "tool_result", {"tool_call_id": "one", "result": {"tool_call_id": "two"}}
    )
    sink.publish.assert_not_awaited()


@pytest.mark.parametrize("source", ["payload", "observer"])
async def test_publication_failure_logs_no_activity_payload_or_exception_message(caplog, source):
    sink = AsyncMock()
    if source == "observer":
        sink.publish.side_effect = RuntimeError("secret-value")
        await _events(sink).on_text_delta("token")
    else:
        await _events(sink).emit("tool_result", {"result": {"result": "secret-value"}})
    assert "publication failed" in caplog.text
    assert "secret-value" not in caplog.text
    assert all(record.exc_info is None for record in caplog.records)
