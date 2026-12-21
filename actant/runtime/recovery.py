"""A failed delivery must not monopolize a bounded scan."""

import asyncio
import logging
import time
from dataclasses import replace

from actant.runtime.interfaces.receipts import Due
from actant.runtime.interfaces.stores import RuntimeStores

logger = logging.getLogger(__name__)


async def defer_failure(
    stores: RuntimeStores,
    kind: str,
    target: Due,
    error: Exception,
    *,
    scope: str,
    due_by: float,
    delay: float,
) -> None:
    """Move only a still-due row behind its peers. Preserve new leases and outcomes."""
    # Validation errors can echo an entire user message. Log a lookup key instead.
    logger.warning(
        "actant.recovery.failed kind=%s key=%s error=%s",
        kind,
        target.key,
        type(error).__name__,
    )
    try:
        async with asyncio.timeout(5):
            async with stores.thread_transaction(target.agent_id, target.thread_id) as tx:
                row = await tx.receipts.get(kind, target.key)
                if not row or row.scope != scope or row.ready_at is None or row.ready_at > due_by:
                    return
                await tx.receipts.put(replace(row, ready_at=max(time.time(), due_by) + delay))
    except Exception as retry_error:
        logger.error(
            "actant.recovery.backoff_failed kind=%s key=%s error=%s",
            kind,
            target.key,
            type(retry_error).__name__,
        )
