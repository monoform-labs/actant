"""The last ownership period survives closure and pruning of run projections."""

from __future__ import annotations

from dataclasses import dataclass

from pydantic import TypeAdapter
from temporalio import activity

from actant.runtime.interfaces.receipts import Receipt
from actant.runtime.interfaces.stores import LockedThread
from actant.runtime.temporal.types import StartedRun
from actant.runtime.types.threads import AgentThread


@dataclass(frozen=True)
class Generation:
    number: int
    run_id: str
    workflow_id: str | None
    execution_id: str | None
    started: StartedRun
    scope: str = ""
    notify: bool = False


_GENERATION = TypeAdapter(Generation)


async def current(tx: LockedThread) -> Generation | None:
    row = await tx.receipts.get("owner", "current")
    return _GENERATION.validate_python(row.data) if row is not None else None


async def generation(tx: LockedThread, run_id: str) -> Generation | None:
    row = await tx.receipts.get("generation", run_id)
    return _GENERATION.validate_python(row.data) if row is not None else None


async def latest_run_id(tx: LockedThread, thread: AgentThread) -> str | None:
    head = await current(tx)
    if head is not None:
        return head.run_id
    if thread.active_run_id is None:
        legacy = await tx.receipts.get("legacy", "cancelled")
        if legacy is not None:
            return str(legacy.data["run_id"])
    return thread.active_run_id


async def acquire(
    tx: LockedThread, run_id: str, started: StartedRun, *, scope: str, notify: bool
) -> Generation:
    previous = await current(tx)
    number = previous.number + 1 if previous is not None else 1
    if previous is None and await tx.receipts.get("legacy", "cancelled"):
        number += 1
    info = activity.info() if activity.in_activity() else None
    owner = Generation(
        number,
        run_id,
        info.workflow_id if info else None,
        info.workflow_run_id if info else None,
        started,
        scope,
        notify,
    )
    data = _GENERATION.dump_python(owner, mode="json")
    await tx.receipts.put(Receipt("generation", run_id, data, position=number))
    await tx.receipts.put(Receipt("owner", "current", data, position=number))
    return owner
