"""Activities that repair and finalize agent-thread state."""

from __future__ import annotations

from temporalio import activity

import actant.runtime.admission as admission
import actant.runtime.batches as batches
import actant.runtime.lineage as lineage
import actant.runtime.name_cleanup as name_cleanup
import actant.runtime.resources as resources
import actant.runtime.stops as stops
from actant.runtime.cancellation import record_cancelled
from actant.runtime.interfaces.receipts import Due
from actant.runtime.temporal.generations import current, latest_run_id
from actant.runtime.temporal.ownership import owns_execution
from actant.runtime.temporal.activities.context import ActivityContext
from actant.runtime.temporal.activities.legacy_cleanup import cleanup_target
from actant.runtime.temporal.types import (
    ActivityName,
    ApplyThreadCancellationInput,
    ClaimInboxInput,
    InboundMessage,
)
from actant.runtime.types.threads import ThreadStatus


class ThreadActivities:
    """Thread-level lifecycle activities."""

    def __init__(self, context: ActivityContext) -> None:
        self.context = context

    @activity.defn(name=ActivityName.CLAIM_INBOX)
    async def claim_inbox(self, payload: ClaimInboxInput) -> list[InboundMessage] | None:
        """A list consumes the hints. None reserves the entire batch for a successor."""
        async with self.context.stores.thread_transaction(
            payload.agent_id, payload.thread_id
        ) as tx:
            thread = await tx.threads.get(payload.agent_id, payload.thread_id)
            owner = await current(tx)
            if owner is None or owner.run_id != payload.run_id or not owns_execution(owner):
                return []
            saved = await tx.receipts.get("batch", payload.batch_id)
            if saved is None and await tx.receipts.get("closing", owner.run_id):
                return None
            if thread.active_run_id != owner.run_id:
                return []
            if saved is not None:
                return await batches.restore(tx, saved, owner.run_id, payload.messages)
            batch = await admission.available(tx, payload.messages)
            opening = await lineage.partition(tx, batch)
            if not await opening.may_interleave(tx, thread, owner):
                return None
            await admission.claim(
                tx,
                batch,
                run_id=owner.run_id,
                generation=owner.number,
                execution_id=owner.execution_id,
            )
            await tx.receipts.put(
                batches.selection("batch", payload.batch_id, owner.run_id, batch)
            )
            return batch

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
        complete = None
        if self.context.cancel_descendants is not None:
            complete = await self.context.cancel_descendants(payload)
        elif self.context.cancel_children is not None:
            complete = await name_cleanup.invoke(
                self.context.stores,
                payload.agent_id,
                payload.thread_id,
                payload.run_id,
                "children",
                self.context.cancel_children,
            )
        await self.release_resources(payload, descendants=complete)

    async def release_resources(
        self, payload: ApplyThreadCancellationInput, *, descendants: bool | None
    ) -> None:
        """Finish the resource obligation for a verified, closed owner."""
        stores = self.context.stores
        async with stores.thread_transaction(payload.agent_id, payload.thread_id) as tx:
            thread = await tx.threads.get(payload.agent_id, payload.thread_id)
            if (
                thread.status != ThreadStatus.CANCELLED
                or thread.active_run_id is not None
                or await latest_run_id(tx, thread) != payload.run_id
            ):
                return
            owner = await resources.owner_for(tx, payload.run_id) if payload.run_id else None
            if owner:
                await resources.reached_cleanup(tx, owner.run_id)
                await stops.acknowledge(tx, owner.run_id, descendants=descendants)
        if owner is not None:
            released = await resources.retire(
                stores,
                self.context.sandboxes,
                Due(payload.agent_id, payload.thread_id, owner.run_id),
            )
        else:
            released = thread.sandbox_id is not None or await resources.release(
                stores,
                self.context.sandboxes,
                payload.thread_id,
                None,
                legacy=(payload.agent_id, payload.run_id),
            )
        async with stores.thread_transaction(payload.agent_id, payload.thread_id) as tx:
            await stops.acknowledge(tx, payload.run_id, cleanup=released, descendants=descendants)
