"""Activities that repair and finalize agent-thread state."""

from __future__ import annotations

from temporalio import activity

from actant.infra.temporal import heartbeating
from actant.runtime.temporal.activities.context import ActivityContext
from actant.runtime.temporal.types import ActivityName, ApplyThreadCancellationInput


class ThreadActivities:
    """Thread-level lifecycle activities."""

    def __init__(self, context: ActivityContext) -> None:
        self.context = context

    @activity.defn(name=ActivityName.APPLY_THREAD_CANCELLATION)
    async def apply_thread_cancellation(self, payload: ApplyThreadCancellationInput) -> None:
        """After a cancelled run: stop the thread's descendants and close its sandbox."""
        async with heartbeating():
            if self.context.cancel_children is not None:
                await self.context.cancel_children(payload.thread_id)
            if self.context.sandboxes is not None:
                # Only the thread's own sandbox: one it names belongs to whoever opened it.
                thread = await self.context.stores.threads.get_or_create(
                    payload.agent_id, payload.thread_id
                )
                if thread.sandbox_id is None:
                    await self.context.sandboxes.close(payload.thread_id)
