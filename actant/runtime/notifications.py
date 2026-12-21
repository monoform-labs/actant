"""Commit a retryable completion with the run it describes."""

from __future__ import annotations

import json
import time
from dataclasses import replace
from uuid import uuid4

from pydantic import TypeAdapter

import actant.runtime.admission as admission
from actant.runtime.completion import RunCompletion
from actant.runtime.interfaces.receipts import Receipt
from actant.runtime.interfaces.stores import LockedThread, RuntimeStores
from actant.runtime.temporal.generations import generation
from actant.tools.base import MetadataKey

_COMPLETION = TypeAdapter(RunCompletion)
RETRY_AFTER = 30.0


def delivery_scope(namespace: str, task_queue: str) -> str:
    return json.dumps([namespace, task_queue], separators=(",", ":"))


def read_completion(row: Receipt) -> RunCompletion:
    return _COMPLETION.validate_python(row.data["event"])


async def record_completion(
    tx: LockedThread, run_id: str, outcome: str, reason: str | None, *, notify: bool = False
) -> Receipt:
    """Freeze the winning event including artifact references before releasing ownership."""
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
        refs = metadata.get(MetadataKey.ARTIFACTS) if isinstance(metadata, dict) else None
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
    now = time.time()
    if due_by is not None and (row.ready_at is None or row.ready_at > due_by):
        return None
    if row.state == "sending" and row.ready_at is not None and row.ready_at > now:
        return None
    data = {**row.data, "attempt": uuid4().hex}
    claim = replace(row, state="sending", ready_at=now + lease_seconds, data=data)
    await tx.receipts.put(claim)
    return claim


async def settle_delivery(stores: RuntimeStores, claim: Receipt, *, delivered: bool) -> bool:
    event = read_completion(claim)
    async with stores.thread_transaction(event.agent_id, event.thread_id) as tx:
        current = await tx.receipts.get("completion", claim.key)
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
