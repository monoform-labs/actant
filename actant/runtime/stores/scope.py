"""A thread transaction only grants access to the task holding its lock."""

import asyncio
from collections.abc import AsyncIterator, Callable, Sequence
from contextlib import asynccontextmanager

from actant.runtime.interfaces.stores import Identity as Identity
from actant.tools.calls import ToolCallRecord


class LockOrder:
    """Catch self-waits and inversions inside a single store before touching a lock."""

    def __init__(self) -> None:
        self._highest: dict[object, Identity] = {}

    def check(self, key: Identity, *, single_writer: bool = False) -> None:
        current = self._highest.get(asyncio.current_task())
        if current is not None and (single_writer or key <= current):
            raise RuntimeError("nested writer would risk deadlock, use thread_transactions")

    @asynccontextmanager
    async def hold(
        self, keys: Sequence[Identity], *, single_writer: bool = False
    ) -> AsyncIterator[None]:
        if not keys:
            yield
            return
        self.check(min(keys), single_writer=single_writer)
        task = asyncio.current_task()
        previous = self._highest.get(task)
        self._highest[task] = max(keys)
        try:
            yield
        finally:
            if previous is None:
                self._highest.pop(task)
            else:
                self._highest[task] = previous


def require_call_owners(
    agent: str, thread: str, turn: str | None, calls: Sequence[ToolCallRecord]
) -> None:
    if any(
        (call.agent_id, call.thread_id, call.turn_id) != (agent, thread, turn) for call in calls
    ):
        raise ValueError("tool call belongs to a different thread or turn")


class Scope:
    def __init__(self, active: Callable[[], bool] | None = None) -> None:
        self._task = asyncio.current_task()
        self._active = active

    def check(self) -> None:
        if (
            self._task is None
            or self._task is not asyncio.current_task()
            or (self._active and not self._active())
        ):
            raise RuntimeError("access requires the original thread transaction and owning task")

    def close(self) -> None:
        self._task = None
        self._active = None
