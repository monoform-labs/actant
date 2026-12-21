"""Commit a retryable completion with the run it describes."""

from __future__ import annotations

import asyncio
import logging
import time
from collections.abc import Awaitable, Callable
from dataclasses import replace
from uuid import uuid4

from pydantic import TypeAdapter

import actant.runtime.admission as admission
from actant.runtime.completion import RunCompletion
from actant.runtime.interfaces.receipts import Receipt
from actant.runtime.interfaces.stores import LockedThread, RuntimeStores
from actant.runtime.temporal.generations import Generation, disarm, generation
from actant.runtime.temporal.types import RunOutcome, positive_duration
from actant.tools.base import MetadataKey
from actant.tools.calls import ToolCallStatus

_COMPLETION = TypeAdapter(RunCompletion)
RETRY_AFTER = 30.0
logger = logging.getLogger(__name__)


def read_completion(row: Receipt) -> RunCompletion:
    return _COMPLETION.validate_python(row.data["event"])


def verified_completion(
    tx: LockedThread, row: Receipt, owner: Generation | None
) -> RunCompletion | None:
    """A terminal event proves only the run and generation it was recorded for."""
    event = read_completion(row)
    if (
        row.kind != "completion"
        or (row.key, tx.agent_id, tx.thread_id) != (event.run_id, event.agent_id, event.thread_id)
        or row.position != (owner.number if owner else 0)
        or row.scope != (owner.scope if owner else "")
        or (owner is not None and owner.run_id != row.key)
        or event.outcome not in set(RunOutcome)
    ):
        return None
    return event


async def record_completion(
    tx: LockedThread, run_id: str, outcome: str, reason: str | None, *, notify: bool = False
) -> Receipt:
    """Freeze the winning event including artifact references before releasing ownership."""
    await disarm(tx, run_id)
    existing = await tx.receipts.get("completion", run_id)
    if existing is not None:
        if notify and existing.state == "recorded":
            existing = replace(existing, state="pending", ready_at=time.time() + RETRY_AFTER)
            await tx.receipts.put(existing)
        return existing

    await admission.finish(tx, run_id, outcome, reason)
    artifacts: list[dict[str, object]] = []
    for call in await tx.tool_calls.get_by_run(run_id):
        if (call.agent_id, call.thread_id) != (tx.agent_id, tx.thread_id):
            continue
        raw = call.result if isinstance(call.result, dict) else {}
        metadata = raw.get("metadata")
        if (
            call.status != ToolCallStatus.COMPLETED
            or raw.get("error") is not None
            or not isinstance(metadata, dict)
            or metadata.get(MetadataKey.TERMINAL) is not True
        ):
            continue
        refs = metadata.get(MetadataKey.ARTIFACTS)
        if isinstance(refs, list):
            artifacts.extend(ref for ref in refs if isinstance(ref, dict))

    owner = await generation(tx, run_id)
    notify = notify or bool(owner and owner.notify)
    event = RunCompletion(tx.agent_id, tx.thread_id, run_id, outcome, reason, tuple(artifacts))
    row = Receipt(
        "completion",
        run_id,
        {"event": _COMPLETION.dump_python(event, mode="json")},
        state="pending" if notify else "recorded",
        position=owner.number if owner else 0,
        scope=owner.scope if owner else "",
        ready_at=time.time() + RETRY_AFTER if notify else None,
    )
    await tx.receipts.put(row)
    return row


async def claim_delivery(
    tx: LockedThread, row: Receipt, *, lease_seconds: float, due_by: float | None = None
) -> Receipt | None:
    """Claim just this attempt. A crashed worker's lease expires without an acknowledgement."""
    if row.state not in ("pending", "sending"):
        return None
    if await tx.receipts.get(row.kind, row.key) != row:
        return None
    now = time.time()
    if due_by is not None and (row.ready_at is None or row.ready_at > due_by):
        return None
    if row.state == "sending" and row.ready_at is not None and row.ready_at > now:
        return None
    deadline = now + positive_duration(lease_seconds).total_seconds()
    data = {**row.data, "attempt": uuid4().hex}
    claim = replace(row, state="sending", ready_at=deadline, data=data)
    await tx.receipts.put(claim)
    return claim


async def publish_claim(
    stores: RuntimeStores,
    agent_id: str,
    thread_id: str,
    claim: Receipt,
    delivery: Callable[[], Awaitable[None]],
) -> bool:
    """Publish outside storage locks. A lost or late reply cannot settle another attempt."""
    try:
        await delivery()
    except (Exception, asyncio.CancelledError):
        # The durable lease still expires if shutdown interrupts this write.
        # A synchronous callback error and a cancellation both end the attempt.
        try:
            await _settle(stores, agent_id, thread_id, claim, delivered=False)
        except Exception as error:
            logger.warning(
                "actant.notification.retry_failed kind=%s error=%s",
                claim.kind,
                type(error).__name__,
            )
        raise
    return await _settle(stores, agent_id, thread_id, claim, delivered=True)


async def _settle(
    stores: RuntimeStores, agent_id: str, thread_id: str, claim: Receipt, *, delivered: bool
) -> bool:
    async with stores.thread_transaction(agent_id, thread_id) as tx:
        current = await tx.receipts.get(claim.kind, claim.key)
        if current is None or current != claim:
            return False
        await tx.receipts.put(
            replace(
                current,
                state="delivered" if delivered else "pending",
                ready_at=None if delivered else time.time() + RETRY_AFTER,
            )
        )
        return True
