"""The worker can project a cancellation even when no API process saw its reply."""

import asyncio
from unittest.mock import AsyncMock

from actant.runtime import (
    CancellationReceipt,
    AgentRuntime,
    CancellationState,
    TemporalRuntimeConfig,
)


async def test_confirmation_is_retryable_after_response_loss_and_scoped_to_queue(
    stores, monkeypatch
):
    from actant.runtime import notifications

    monkeypatch.setattr(notifications, "RETRY_AFTER", 0.0)
    attempts = []
    client = AsyncMock()
    client.namespace = "local"

    async def notify(stop: CancellationReceipt) -> None:
        # No storage lock is held across the consumer.
        assert await rt.cancellation_receipt("a", "t", stop.operation_id) == stop
        attempts.append(stop)
        if len(attempts) == 1:
            raise TimeoutError("lost after downstream commit")

    rt = AgentRuntime(client=client, stores=stores, cancellation_handler=notify)
    async with stores.thread_transaction("a", "t") as tx:
        await rt.admit_message(tx, "one")
    result = await rt.cancel_thread("a", "t", operation_id="stop")
    assert result.state == CancellationState.CONFIRMED
    other = AgentRuntime(
        client=client,
        stores=stores,
        cancellation_handler=notify,
        config=TemporalRuntimeConfig(task_queue="other"),
    )
    assert await other.reconcile_pending() == 0
    assert not attempts
    assert await rt.reconcile_pending() == 0 and attempts == [result]
    assert sum(await asyncio.gather(rt.reconcile_pending(), rt.reconcile_pending())) == 1
    assert attempts == [result, result]
    assert await rt.cancel_thread("a", "t", operation_id="stop") == result
    assert await rt.reconcile_pending() == 0
