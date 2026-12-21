"""Small application records that share a commit with the thread and its inbox."""

from actant.runtime.interfaces.receipts import Receipt
from actant.runtime.interfaces.stores import LockedThread
from actant.runtime.temporal.generations import latest_run_id


async def current_run_id(tx: LockedThread) -> str | None:
    """The recorded owner, including after close. None means there is no ownership evidence."""
    return await latest_run_id(tx, await tx.threads.get(tx.agent_id, tx.thread_id))


async def read_checkpoint(tx: LockedThread, key: str) -> str | None:
    row = await tx.receipts.get("application", key)
    return str(row.data["value"]) if row else None


async def write_checkpoint(tx: LockedThread, key: str, value: str) -> None:
    """The application owns the format and must use the same lock to compare and replace."""
    await tx.receipts.put(Receipt("application", key, {"value": value}))
