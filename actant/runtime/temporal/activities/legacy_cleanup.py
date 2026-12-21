"""Recover the owner of a cleanup scheduled before run IDs were carried."""

from __future__ import annotations

import logging
from dataclasses import replace

from temporalio import activity

from actant.runtime.interfaces.receipts import Receipt
from actant.runtime.interfaces.stores import RuntimeStores
import actant.runtime.temporal.generations as generations
from actant.runtime.temporal.types import ActivityName, ApplyThreadCancellationInput
from actant.runtime.types.threads import RunStatus, ThreadStatus

logger = logging.getLogger(__name__)


async def _scheduled_owner(payload: ApplyThreadCancellationInput) -> str | None:
    """Check the actual source execution's scheduled turn, outside the thread lock."""
    if not activity.in_activity() or not hasattr(activity, "client"):
        return None
    info = activity.info()
    if not info.workflow_id or not info.workflow_run_id:
        return None
    client = activity.client()
    handle = client.get_workflow_handle(info.workflow_id, run_id=info.workflow_run_id)
    history = await handle.fetch_history()
    for event in reversed(history.events):
        if not event.HasField("activity_task_scheduled_event_attributes"):
            continue
        task = event.activity_task_scheduled_event_attributes
        if task.activity_type.name != ActivityName.RUN_TURN.value:
            continue
        values = await client.data_converter.decode(task.input.payloads)
        if len(values) != 1 or not isinstance(values[0], dict):
            return None
        data = values[0]
        if (data.get("agent_id"), data.get("thread_id")) != (payload.agent_id, payload.thread_id):
            return None
        value = data.get("run_id")
        return value if isinstance(value, str) else None
    return None


async def cleanup_target(
    stores: RuntimeStores, payload: ApplyThreadCancellationInput
) -> ApplyThreadCancellationInput | None:
    """A missing ID never authorizes cancellation of a live or replacement run."""
    agent, thread_id = payload.agent_id, payload.thread_id
    info = activity.info() if activity.in_activity() else None
    async with stores.thread_transaction(agent, thread_id) as tx:
        owner = await generations.current(tx)
        if owner and payload.run_id is not None:
            return payload
        thread = await tx.threads.get(agent, thread_id)
        if owner is None and payload.run_id is not None and thread.active_run_id == payload.run_id:
            return payload
        runs = await tx.runs.list_for_thread(agent, thread_id)
        if owner is None and not runs and thread.active_run_id is None and payload.run_id is None:
            return payload
    proof = await _scheduled_owner(payload) if owner is None else None
    async with stores.thread_transaction(agent, thread_id) as tx:
        thread = await tx.threads.get(agent, thread_id)
        runs = await tx.runs.list_for_thread(agent, thread_id)
        if (
            thread.status == ThreadStatus.CANCELLED
            and thread.active_run_id is None
            and await generations.current(tx) == owner
            and len(runs) == 1
            and runs[0].status == RunStatus.CANCELLED
            and payload.run_id in (None, runs[0].id)
        ):
            run_id = runs[0].id
            if (
                owner is not None
                and owner.number == 1
                and owner.run_id == run_id
                and (
                    (info is None and owner.execution_id is None)
                    or (info is not None and info.workflow_run_id == owner.execution_id)
                )
            ):
                return replace(payload, run_id=run_id)
            if owner is None and proof == run_id:
                await tx.receipts.put(
                    Receipt(
                        "legacy",
                        "cancelled",
                        {"run_id": run_id, "execution": info.workflow_run_id if info else None},
                    )
                )
                return replace(payload, run_id=run_id)
        logger.warning("actant.cleanup.unresolved agent=%s thread=%s", agent, thread_id)
        await tx.receipts.put(
            Receipt(
                "cleanup",
                (info.workflow_run_id if info else None) or "legacy",
                {"run_id": payload.run_id},
                state="unresolved",
            )
        )
        return None
