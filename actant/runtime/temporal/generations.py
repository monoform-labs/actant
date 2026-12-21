"""The last ownership period survives closure and pruning of run projections."""

from __future__ import annotations

import time
from dataclasses import dataclass, replace

from pydantic import TypeAdapter
from actant.runtime.temporal.binding import bound_activity
from actant.infra.sandbox.access import SandboxAccess

from actant.runtime.interfaces.receipts import Receipt
from actant.runtime.interfaces.stores import LockedThread
from actant.runtime.temporal.types import ActivityName, StartedRun
from actant.runtime.types.threads import AgentThread


@dataclass(frozen=True)
class SandboxGrant:
    """The selection the thread opened with, retained for access and cleanup."""

    sandbox_id: str | None
    access: SandboxAccess | None

    @classmethod
    def of(cls, thread: AgentThread) -> SandboxGrant:
        return cls(thread.sandbox_id, thread.sandbox_access)


@dataclass(frozen=True)
class Generation:
    number: int
    run_id: str
    workflow_id: str | None
    execution_id: str | None
    started: StartedRun
    scope: str = ""
    notify: bool = False
    sandbox: SandboxGrant | None = None


_GENERATION = TypeAdapter(Generation)
CHECK_INTERVAL = 300.0


async def disarm(tx: LockedThread, run_id: str) -> None:
    """Keep the durable owner after closing, without scheduling any more probes."""
    row = await tx.receipts.get("owner", "current")
    if row and row.ready_at is not None and row.data.get("run_id") == run_id:
        await tx.receipts.put(replace(row, ready_at=None))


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
    tx: LockedThread,
    run_id: str,
    started: StartedRun,
    *,
    scope: str,
    notify: bool,
    sandbox: SandboxGrant,
) -> Generation:
    previous = await current(tx)
    number = previous.number + 1 if previous is not None else 1
    if previous is None and await tx.receipts.get("legacy", "cancelled"):
        number += 1
    info = bound_activity()
    owner = Generation(
        number,
        run_id,
        info.workflow_id if info else None,
        info.workflow_run_id if info else None,
        started,
        scope,
        notify,
        sandbox,
    )
    data = _GENERATION.dump_python(owner, mode="json")
    await tx.receipts.put(Receipt("generation", run_id, data, position=number))
    # Local runs can also execute inside an unrelated Temporal activity.
    # Only a start scheduled by the thread workflow has a managed lifetime.
    managed = (
        info is not None
        and info.activity_type == ActivityName.START_RUN.value
        and info.workflow_type == "AgentThreadWorkflow"
        and owner.workflow_id
        and owner.execution_id
    )
    await tx.receipts.put(
        Receipt(
            "owner",
            "current",
            data,
            position=number,
            scope=scope,
            ready_at=time.time() + CHECK_INTERVAL if managed else None,
        )
    )
    return owner
