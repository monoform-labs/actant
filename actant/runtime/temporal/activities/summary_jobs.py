"""A foreground summary and the result returned by retries share one commit."""

from dataclasses import asdict

from pydantic import TypeAdapter

from actant.runtime.compaction import ModelView
from actant.runtime.interfaces.receipts import Receipt
from actant.runtime.interfaces.stores import LockedThread
from actant.runtime.temporal.activities.decisions import fingerprint
from actant.runtime.temporal.types import CompactContextInput, CompactionOutcome

_OUTCOME = TypeAdapter(CompactionOutcome)


def job_id(payload: CompactContextInput) -> str:
    # Includes the run, turn, source revision, boundary, carry set and policy.
    return fingerprint(asdict(payload))


def source_revision(view: ModelView, end: int) -> str:
    return fingerprint([view.compaction_id, view.ids[:end]])


async def outcome(tx: LockedThread, key: str) -> CompactionOutcome | None:
    row = await tx.receipts.get("compaction", key)
    return _OUTCOME.validate_python(row.data) if row is not None else None


async def commit(tx: LockedThread, key: str, result: CompactionOutcome) -> None:
    await tx.receipts.put(Receipt("compaction", key, asdict(result), state="stored"))
