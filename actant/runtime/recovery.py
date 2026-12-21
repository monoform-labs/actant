"""A failed delivery must not monopolize a bounded scan."""

import asyncio
import logging
import time
from collections.abc import Awaitable, Callable, Coroutine
from dataclasses import replace
from hashlib import sha256
from typing import Any

from actant.runtime.interfaces.receipts import Due
from actant.runtime.interfaces.stores import RuntimeStores

logger = logging.getLogger(__name__)
POLL_INTERVAL = 10.0
Scan = Callable[[int], Coroutine[Any, Any, int]]


async def once(scans: dict[str, Scan], limit: int) -> int:
    """Finish every started channel before returning a count or surfacing a scan error."""
    if type(limit) is not int or limit < 0:
        raise ValueError("recovery limit must be a nonnegative integer")
    if not limit:
        return 0
    results = await asyncio.gather(
        *(scan(limit) for scan in scans.values()), return_exceptions=True
    )
    total = 0
    for result in results:
        if isinstance(result, BaseException):
            raise result
        total += result
    return total


async def poll(scans: dict[str, Scan], limit: int = 32) -> None:
    """Give every channel its own clock. Shutdown joins all in-flight scans."""
    async with asyncio.TaskGroup() as group:
        for channel, scan in scans.items():
            group.create_task(_poll(channel, scan, limit), name=f"actant.recovery.{channel}")


async def _poll(channel: str, scan: Scan, limit: int) -> None:
    parent = asyncio.current_task()
    assert parent is not None
    while True:
        try:
            # A callback cancelling itself must not cancel its supervisor.
            await asyncio.create_task(scan(limit))
        except (Exception, asyncio.CancelledError) as error:
            if parent.cancelling():
                raise asyncio.CancelledError() from None
            logger.warning(
                "actant.recovery.scan_failed kind=%s error=%s", channel, type(error).__name__
            )
        if parent.cancelling():
            raise asyncio.CancelledError()
        await asyncio.sleep(POLL_INTERVAL)


async def sweep(
    stores: RuntimeStores,
    kind: str,
    scope: str,
    limit: int,
    deliver: Callable[[Due, float], Awaitable[bool]],
    *,
    timeout: float,
    delay: float = 30.0,
) -> int:
    """Every channel must move past an item that failed before it could take a lease."""
    before = time.time()
    count = 0
    for target in await stores.due_receipts(kind, scope, before=before, limit=limit):
        try:
            async with asyncio.timeout(timeout):
                delivered = await deliver(target, before)
        except Exception as error:
            await defer_failure(
                stores, kind, target, error, scope=scope, due_by=before, delay=delay
            )
        else:
            if delivered:
                count += 1
            else:
                await defer_failure(
                    stores, kind, target, None, scope=scope, due_by=before, delay=delay
                )
    return count


async def defer_failure(
    stores: RuntimeStores,
    kind: str,
    target: Due,
    error: Exception | None,
    *,
    scope: str,
    due_by: float,
    delay: float,
) -> None:
    """Move only a still-due row behind its peers. Preserve new leases and outcomes."""
    # Keys and exception messages can both contain application data.
    reference = sha256(target.key.encode()).hexdigest()[:16]
    if error is not None:
        logger.warning(
            "actant.recovery.failed kind=%s ref=%s error=%s", kind, reference, type(error).__name__
        )
    try:
        async with asyncio.timeout(5):
            async with stores.thread_transaction(target.agent_id, target.thread_id) as tx:
                row = await tx.receipts.get(kind, target.key)
                if not row or row.scope != scope or row.ready_at is None or row.ready_at > due_by:
                    return
                if error is None:
                    logger.warning("actant.recovery.deferred kind=%s ref=%s", kind, reference)
                await tx.receipts.put(replace(row, ready_at=max(time.time(), due_by) + delay))
    except Exception as retry_error:
        logger.error(
            "actant.recovery.backoff_failed kind=%s ref=%s error=%s",
            kind,
            reference,
            type(retry_error).__name__,
        )
