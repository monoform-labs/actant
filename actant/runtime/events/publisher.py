"""Transport-neutral runtime event protocols."""

from __future__ import annotations

from collections.abc import AsyncIterator
from copy import deepcopy
from typing import Protocol
import logging

from actant.core import JSONObject
from actant.runtime.events.payloads import PAYLOAD_MODELS


class EventSink(Protocol):
    """Worker-side destination for live runtime events."""

    async def publish(self, channel: str, event: JSONObject) -> None: ...


class EventSource(Protocol):
    """Application-side source of live runtime events."""

    def subscribe(self, channel: str) -> AsyncIterator[JSONObject]: ...


class EventPublisher(EventSink, EventSource, Protocol):
    """Combined event sink/source retained for in-process brokers.

    The Temporal runtime emits hook events from inside activities (turn
    deltas, tool results, completion). Apps wire their own publisher
    (Redis pubsub, SSE bus, websockets) to receive them.
    """


log = logging.getLogger(__name__)


class ScopedEventSink:
    def __init__(
        self,
        sink: EventSink | None,
        agent_id: str,
        run_id: str | None,
        turn_id: str | None,
        turn_index: int | None = None,
        *,
        thread_id: str | None = None,
    ) -> None:
        self.sink = sink
        self._thread_id = thread_id
        self._identity: JSONObject = {"agent_id": agent_id}
        if run_id is not None:
            self._identity["run_id"] = run_id
        if turn_id is not None:
            self._identity.update({"turn_id": turn_id, "turn_uid": turn_id})

        if turn_index is not None:
            self._identity["turn_index"] = turn_index

    @property
    def identity(self) -> JSONObject:
        return self._identity.copy()

    def _payload(self, channel: str, event: JSONObject) -> JSONObject:
        """Refuse conflicting attribution instead of relabelling a late event."""
        thread = self._thread_id
        if thread is not None and (
            channel != f"thread:{thread}" or event.get("thread_id", thread) != thread
        ):
            raise ValueError("event belongs to another thread")
        data = event.get("data", {})
        if not isinstance(data, dict):
            raise ValueError("invalid event data")
        for key in ("agent_id", "run_id", "turn_id", "turn_uid", "turn_index"):
            if key not in self._identity and thread is None:
                continue
            expected = self._identity.get(key)
            for source in (event, data):
                if key in source and (
                    source[key] != expected or type(source[key]) is not type(expected)
                ):
                    raise ValueError("event belongs to another activity")
        if thread is not None and data.get("thread_id", thread) != thread:
            raise ValueError("conflicting thread on event data")
        if event.get("type") == "turn_start" and "turn_index" in self._identity:
            turn = data.get("turn")
            if type(turn) is not int or turn != self._identity["turn_index"]:
                raise ValueError("conflicting turn number")
        if event.get("type") in ("tool_result", "tool_resolved"):
            result = data.get("result")
            if isinstance(result, dict) and result.get("tool_call_id") is not None:
                if result["tool_call_id"] != data.get("tool_call_id"):
                    raise ValueError("conflicting tool call")
        payload: JSONObject = {**event, "data": {**data, **self._identity}}
        if thread is not None:
            payload["thread_id"] = thread
        return payload

    async def publish(self, channel: str, event: JSONObject) -> None:
        if self.sink is None:
            return
        try:
            payload = self._payload(channel, event)
            kind = event.get("type")
            model = PAYLOAD_MODELS.get(kind) if isinstance(kind, str) else None
            if model is not None:
                payload["data"] = model.model_validate(payload["data"]).model_dump(
                    mode="json", exclude_unset=True
                )
            await self.sink.publish(channel, deepcopy(payload))
        except Exception as error:
            log.warning("runtime event publication failed error=%s", type(error).__name__)
