"""Measure the actual queued writer, without dispatch or a live model."""

import os
from time import perf_counter, time
from unittest.mock import Mock
from uuid import uuid4

import pytest
from runtime_fixtures import postgres_stores
from sql_work import measure

from actant.runtime import AgentRuntime, admission

SIZES = [1, 8, 32, 128, 512] if os.getenv("ACTANT_MEASURE_QUEUE") == "1" else [1, 8]


@pytest.mark.parametrize("size", SIZES)
async def test_cost_of_queueing_one_thread(size: int):
    async with postgres_stores("queue_" + uuid4().hex) as stores:
        runtime = AgentRuntime(client=Mock(), stores=stores)
        content = "x" * 256

        async def admit(index: int):
            start = perf_counter()
            async with stores.thread_transaction("a", "t") as tx:
                locked = perf_counter()
                receipt = await runtime.admit_message(tx, content, key=str(index))
            assert receipt.position == index + 1
            return receipt, (locked - start) * 1_000, (perf_counter() - locked) * 1_000

        with measure(stores) as total:
            for i in range(size - 1):
                await admit(i)
            with measure(stores) as last:
                receipt, acquire_ms, hold_ms = await admit(size - 1)
        assert total.transactions == size
        assert last.transactions == 1
        assert 0 < last.statements <= 12
        assert total.statements <= size * 12
        assert 0 < last.rows <= 8
        assert total.rows <= size * 8

        with measure(stores) as retry:
            assert (await admit(size - 1))[0] == receipt
        with measure(stores) as conflict:
            async with stores.thread_transaction("a", "t") as tx:
                with pytest.raises(admission.MessageConflict):
                    await runtime.admit_message(tx, "different", key=str(size - 1))
        assert max(retry.statements, conflict.statements) <= 5
        async with stores.thread_transaction("a", "t") as tx:
            pending = await tx.receipts.ordered("inbox", state="accepted")
            assert [r.position for r in pending] == list(range(1, size + 1))
            oldest = pending[0].ready_at
            assert oldest is not None
        print(
            f"depth={size} new={total} last={last} retry={retry} conflict={conflict} "
            f"acquire_ms={acquire_ms:.2f} hold_ms={hold_ms:.2f} oldest_ms={(time() - oldest) * 1000:.2f}"
        )


async def test_admission_after_rollback_has_one_durable_result():
    async with postgres_stores("repair_" + uuid4().hex) as stores:
        runtime = AgentRuntime(client=Mock(), stores=stores)
        attempted = None
        with pytest.raises(RuntimeError, match="abort"):
            async with stores.thread_transaction("a", "t") as tx:
                attempted = await runtime.admit_message(tx, "retry", key="key")
                raise RuntimeError("abort")
        with measure(stores) as repair:
            async with stores.thread_transaction("a", "t") as tx:
                saved = await runtime.admit_message(tx, "retry", key="key", require_new=True)
        assert saved == attempted
        assert repair.transactions == 1
        print(f"attempts=2 repair={repair}")
