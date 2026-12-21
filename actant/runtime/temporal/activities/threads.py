"""Activities that repair and finalize agent-thread state."""

from __future__ import annotations

from temporalio import activity

from actant.runtime.cancellation import record_cancelled
from actant.runtime.temporal.generations import latest_run_id
from actant.runtime.temporal.activities.context import ActivityContext
from actant.runtime.temporal.activities.legacy_cleanup import cleanup_target
from actant.runtime.temporal.types import ActivityName, ApplyThreadCancellationInput
from actant.runtime.types.threads import ThreadStatus


class ThreadActivities:
    """Thread-level lifecycle activities."""

    def __init__(self, context: ActivityContext) -> None:
        self.context = context

    @activity.defn(name=ActivityName.APPLY_THREAD_CANCELLATION)
    async def apply_thread_cancellation(self, payload: ApplyThreadCancellationInput) -> None:
        """Idempotently repair projections and transcripts after cancellation."""
        target = await cleanup_target(self.context.stores, payload)
        if target is None:
            return
        payload = target
        if not await record_cancelled(
            self.context.stores,
            payload.agent_id,
            payload.thread_id,
            expected_run_id=payload.run_id,
        ):
            return
        if self.context.cancel_children is not None:
            await self.context.cancel_children(payload.thread_id)
        if self.context.sandboxes is not None:
            # Descendant cancellation may have taken long enough for a new
            # run to start. A named sandbox belongs to whoever opened it.
            async with self.context.stores.thread_transaction(
                payload.agent_id, payload.thread_id
            ) as tx:
                thread = await tx.threads.get(payload.agent_id, payload.thread_id)
                if (
                    thread.status != ThreadStatus.CANCELLED
                    or thread.active_run_id is not None
                    or thread.sandbox_id is not None
                    or await latest_run_id(tx, thread) != payload.run_id
                ):
                    return
            await self.context.sandboxes.close(payload.thread_id)
