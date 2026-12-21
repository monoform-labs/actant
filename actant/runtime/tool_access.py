"""Observe a tool call and the evidence that permits this worker to act on it."""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol, runtime_checkable

from actant.infra.json_values import fingerprint
from actant.runtime.interfaces.receipts import Receipt
from actant.runtime.interfaces.stores import LockedThread
from actant.runtime.stores.scope import Identity
import actant.runtime.temporal.generations as generations
from actant.runtime.temporal.ownership import is_active_run, worker_matches
from actant.runtime.tool_grants import Grant, offered_for_head
from actant.runtime.types.threads import AgentRun, AgentThread
from actant.tools.calls import ToolCallRecord, ToolCallStatus


@runtime_checkable
class _Reader(Protocol):
    async def thread_run(
        self, key: Identity, run_id: str
    ) -> tuple[AgentThread, AgentRun | None]: ...
    async def records(
        self, requests: Sequence[tuple[str, str, str, str]]
    ) -> dict[tuple[str, str, str, str], Receipt]: ...


@dataclass(frozen=True)
class Observation:
    record: ToolCallRecord
    thread: AgentThread
    writable: bool
    head: Receipt | None

    def matches(self, record: ToolCallRecord, expected: ToolCallStatus) -> bool:
        return (
            self.writable
            and self.record.status == expected
            and self.record == record
            and fingerprint(self.record.args) == fingerprint(record.args)
        )

    async def grant(self, tx: LockedThread) -> Grant | None:
        return await offered_for_head(tx, self.record, self.head) if self.writable else None


async def observe(
    tx: LockedThread, run_id: str, call_id: str, *, settling: bool = False
) -> Observation | None:
    """A worker may read its own saved result after it has lost permission to write."""
    key = tx.agent_id, tx.thread_id
    if isinstance(tx.group, _Reader):
        rows = await tx.group.records(
            [
                (*key, "owner", "current"),
                (*key, "generation", run_id),
                (*key, "closing", run_id),
                (*key, "turn_head", run_id),
            ]
        )
        owner = generations.decode(rows.get((*key, "owner", "current")))
        original = generations.decode(rows.get((*key, "generation", run_id)), run_id)
        closing = (*key, "closing", run_id) in rows
        head = rows.get((*key, "turn_head", run_id))
    else:
        owner = await generations.current(tx)
        original = await generations.generation(tx, run_id)
        closing = await tx.receipts.get("closing", run_id) is not None
        head = await tx.receipts.get("turn_head", run_id)
    if not worker_matches(run_id, owner, original):
        return None
    try:
        record = await tx.tool_calls.get(call_id)
    except KeyError:
        return None
    if (record.agent_id, record.thread_id, record.run_id, record.id) != (*key, run_id, call_id):
        return None
    if isinstance(tx.group, _Reader):
        thread, run = await tx.group.thread_run(key, run_id)
    else:
        thread = await tx.threads.get(*key)
        try:
            run = await tx.runs.get(run_id)
        except KeyError:
            run = None
    if (thread.agent_id, thread.id) != key:
        return None
    # A stop can still accept the outcome of an invocation it already authorized.
    writable = (
        run is not None
        and run.id == run_id
        and is_active_run(thread, run)
        and (
            settling
            or (not closing and worker_matches(run_id, owner, original, sandbox_for=thread))
        )
    )
    return Observation(record, thread, writable, head)
