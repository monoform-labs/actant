"""A foreground summary and the result returned by retries share one commit."""

from dataclasses import asdict

from pydantic import TypeAdapter
from temporalio.exceptions import ApplicationError

from actant.runtime.summary_input import revision
from actant.runtime.compaction import ModelView, pending_start
from actant.runtime.interfaces.receipts import Receipt
from actant.runtime.interfaces.stores import LockedThread
from actant.infra.json_values import fingerprint
from actant.runtime.temporal.generations import generation
from actant.runtime.temporal.types import (
    CompactContextInput,
    CompactionOutcome,
    CompactionTrigger,
    RunTurnInput,
)

_OUTCOME = TypeAdapter(CompactionOutcome)


def job_id(payload: CompactContextInput) -> str:
    # Includes the run, turn, source revision, boundary, carry set and policy.
    return fingerprint(asdict(payload))


def source_revision(view: ModelView, end: int) -> str:
    return revision(view.compaction_id, view.ids[:end])


async def select(
    tx: LockedThread,
    payload: RunTurnInput,
    trigger: CompactionTrigger,
    *,
    background: bool = False,
) -> None:
    """Bind the boundary, policy and carry set measured on this attempt."""
    config = payload.context_compaction
    if config is None:
        raise ValueError("compaction requires a policy")
    job = CompactContextInput(
        payload.agent_id,
        payload.thread_id,
        payload.run_id,
        payload.turn_id,
        payload.turn_index,
        trigger,
        config,
    )
    kind = "background" if background else "foreground"
    await tx.receipts.put(Receipt(kind, payload.turn_id, {"job": job_id(job)}))


async def selected(
    tx: LockedThread,
    run_id: str,
    turn_id: str,
    key: str,
    *,
    legacy: bool,
    background: bool = False,
) -> bool:
    row = await tx.receipts.get("background" if background else "foreground", turn_id)
    if row is not None:
        return row.data.get("job") == key
    # Old workflows measured before a turn reservation existed. A missing
    # receipt for a newly reserved turn cannot switch back to that protocol.
    return (
        legacy
        and await generation(tx, run_id) is None
        and await tx.receipts.get("turn", turn_id) is None
    )


def boundary(view: ModelView, trigger: CompactionTrigger) -> int:
    """Rebuild an old boundary without consuming a report appended since measurement."""
    floor = int(view.compaction is not None)
    pending = pending_start(view.messages, floor=floor)
    if trigger.through is not None:
        cut = view.ids.index(trigger.through) + 1 if trigger.through in view.ids else 0
    elif trigger.carried:
        first = trigger.carried[0]
        cut = view.ids.index(first) if first in view.ids else 0
    else:
        cut = pending
    if (
        not floor < cut <= pending
        or view.ids[cut : cut + len(trigger.carried)] != trigger.carried
        or (
            trigger.source_revision is not None
            and source_revision(view, cut) != trigger.source_revision
        )
    ):
        raise ApplicationError(
            "the summary boundary is no longer in the context",
            type="StaleCompaction",
            non_retryable=True,
        )
    return cut


async def outcome(tx: LockedThread, key: str) -> CompactionOutcome | None:
    row = await tx.receipts.get("compaction", key)
    return _OUTCOME.validate_python(row.data) if row is not None else None


async def commit(tx: LockedThread, key: str, result: CompactionOutcome) -> None:
    await tx.receipts.put(Receipt("compaction", key, asdict(result), state="stored"))
