"""Activities that repair and finalize agent-thread state."""

from __future__ import annotations

from temporalio import activity

from actant.infra.temporal import heartbeating
from actant.runtime.temporal.activities.context import ActivityContext
from actant.runtime.temporal.types import ActivityName, FinalizeRunInput
from actant.runtime.types.threads import ThreadStatus


class ThreadActivities:
    """Thread-level lifecycle activities."""

    def __init__(self, context: ActivityContext) -> None:
        self.context = context

    @activity.defn(name=ActivityName.APPLY_THREAD_CANCELLATION)
    async def apply_thread_cancellation(self, payload: FinalizeRunInput) -> None:
        """After a cancelled run: stop the children it started and close the thread's sandbox.
        Done late, it leaves alone what a newer run has started or works in, and a sandbox
        a subagent of an earlier run still works in."""
        async with heartbeating():
            if self.context.runtime is not None:
                await self.context.runtime.cancel_children(payload.thread_id, payload.run_id)
            if self.context.sandboxes is None:
                return
            stores = self.context.stores
            thread = await stores.threads.get(payload.agent_id, payload.thread_id)
            newest = (await stores.runs.list_for_thread(payload.agent_id, payload.thread_id))[0]
            children = await stores.threads.list_children(payload.thread_id)
            shared = any(
                child.sandbox_id == payload.thread_id and child.status is ThreadStatus.ACTIVE
                for child in children
            )
            # A sandbox the thread names belongs to whoever opened it.
            if thread.sandbox_id is None and newest.id == payload.run_id and not shared:
                await self.context.sandboxes.close(payload.thread_id)
