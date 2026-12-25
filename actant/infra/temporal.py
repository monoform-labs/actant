"""Temporal helpers any actant worker uses, agent or not: the workflow runner, and
heartbeats for an activity while slow work runs inside it.

A Temporal activity with a heartbeat timeout is retried as lost when it stops beating.
Work that waits minutes on something else (a sandbox opening, a pull, a push, a call
into a service host) beats on a timer while it runs, so the caller's activity is not
mistaken for a dead worker. Outside an activity it does nothing.
"""

from __future__ import annotations

import asyncio
import contextlib
from collections.abc import AsyncIterator

from temporalio import activity
from temporalio.worker.workflow_sandbox import SandboxedWorkflowRunner, SandboxRestrictions

#: Temporal's sandbox imports again, for every workflow it starts, each module it does not pass
#: through. Importing ``AgentThreadWorkflow`` imports ``actant.runtime`` as its package, which
#: took about 5.5 s of CPU per thread workflow. actant keeps no module state a workflow could
#: read nondeterministically, so it is imported once.
WORKFLOW_RUNNER = SandboxedWorkflowRunner(
    restrictions=SandboxRestrictions.default.with_passthrough_modules("actant")
)

#: How often a beat is sent: well inside any heartbeat timeout worth setting.
HEARTBEAT_EVERY_S = 30.0


def worker_stopping() -> bool:
    """Whether this is an activity its worker is leaving to another to finish."""
    return activity.in_activity() and activity.is_worker_shutdown()


@contextlib.asynccontextmanager
async def heartbeating(every_s: float | None = None) -> AsyncIterator[None]:
    """Heartbeat the current activity while the body runs: every ``every_s``
    (``HEARTBEAT_EVERY_S``), and at least three times within its heartbeat timeout."""
    if not activity.in_activity():
        yield
        return

    interval = HEARTBEAT_EVERY_S if every_s is None else every_s
    timeout = activity.info().heartbeat_timeout
    if timeout:
        interval = min(interval, timeout.total_seconds() / 3)

    async def beat() -> None:
        while True:
            await asyncio.sleep(interval)
            activity.heartbeat()

    ticker = asyncio.create_task(beat())
    try:
        yield
    finally:
        ticker.cancel()
        await asyncio.gather(ticker, return_exceptions=True)
