"""A failed delivery must not monopolize a bounded scan."""

import asyncio
import logging
import time
from collections import deque
from collections.abc import Awaitable, Callable, Coroutine, Sequence
from dataclasses import replace
from hashlib import sha256
from typing import Any, Protocol, runtime_checkable

from actant.runtime.interfaces.receipts import Due
from actant.runtime.interfaces.stores import RuntimeStores
from actant.runtime.stores.scope import Identity

logger = logging.getLogger(__name__)
POLL_INTERVAL = 10.0
Scan = Callable[[int], Coroutine[Any, Any, int]]


async def once(scans: dict[str, Scan], limit: int) -> int:
    """Finish every started channel before returning a count or surfacing a scan error."""
    if type(limit) is not int or limit < 0:
        raise ValueError("recovery limit must be a nonnegative integer")
    if not limit:
        return 0
    return await _joined(*(scan(limit) for scan in scans.values()))


async def _joined(*jobs: Coroutine[Any, Any, int]) -> int:
    results = await asyncio.gather(*jobs, return_exceptions=True)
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


@runtime_checkable
class _PeerReader(Protocol):
    async def due_outside(
        self, kind: str, scope: str, *, before: float, limit: int, excluded: Sequence[Identity]
    ) -> list[Due]: ...


async def _queues(
    stores: RuntimeStores, kind: str, scope: str, before: float, limit: int
) -> deque[deque[Due]]:
    first = await stores.due_receipts(kind, scope, before=before, limit=limit)
    owners: dict[Identity, deque[Due]] = {}
    for item in first:
        owners.setdefault((item.agent_id, item.thread_id), deque()).append(item)
    # A hot thread can fill the entire oldest-first page. Seek beyond those owners
    # once, keeping the original cutoff and the original limit on actual deliveries.
    if len(first) == limit and len(owners) < min(4, limit) and isinstance(stores, _PeerReader):
        others = await stores.due_outside(
            kind, scope, before=before, limit=limit - len(owners), excluded=list(owners)
        )
        for item in others:
            owners.setdefault((item.agent_id, item.thread_id), deque()).append(item)
    return deque(owners.values())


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
    """Rotate per-thread queues with at most two independent deliveries per channel."""
    before = time.time()
    queues = await _queues(stores, kind, scope, before, limit)
    owners = len(queues)
    oldest = min((q[0].ready_at for q in queues if q[0].ready_at is not None), default=before)
    remaining = limit

    async def worker() -> int:
        nonlocal remaining
        count = 0
        while queues and remaining > 0:
            # Remove the whole thread before suspending. No other worker in this sweep
            # can enter its next callback until this one has settled.
            remaining -= 1
            queue = queues.popleft()
            target = queue.popleft()
            try:
                async with asyncio.timeout(timeout):
                    delivered = await deliver(target, before)
            except Exception as error:
                await defer_failure(
                    stores, kind, target, error, scope=scope, due_by=before, delay=delay
                )
                # Leave this thread's remaining work to a fresh scan after a hard failure.
                continue
            if delivered:
                count += 1
            else:
                await defer_failure(
                    stores, kind, target, None, scope=scope, due_by=before, delay=delay
                )
            if queue:
                queues.append(queue)
        return count

    count = await _joined(worker(), worker()) if owners > 1 else await worker()
    logger.debug(
        "actant.recovery.scan kind=%s threads=%d attempted=%d delivered=%d oldest_due_s=%.3f",
        kind,
        owners,
        limit - remaining,
        count,
        max(0.0, before - oldest),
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
                if (
                    not row
                    or row.scope != scope
                    or row.ready_at is None
                    or row.ready_at > due_by
                    or (target.ready_at is not None and target.ready_at != row.ready_at)
                ):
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
