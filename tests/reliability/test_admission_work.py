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


async def test_claiming_an_ordered_prefix_has_bounded_sql():
    from temporalio.converter import DataConverter

    async with postgres_stores("claim_" + uuid4().hex) as stores:
        runtime = AgentRuntime(client=Mock(), stores=stores)
        async with stores.thread_transaction("a", "t") as tx:
            for index in range(129):
                await runtime.admit_message(tx, "x" * 256, key=f"msg-{index}")
            offered = [
                admission.decode(tx, row).message for row in await tx.receipts.ordered("inbox")
            ]
            with measure(stores) as work:
                selected = await admission.available(tx, list(reversed(offered[:128])))
                assert selected == offered[:128]
                await admission.claim(tx, selected, run_id="r", generation=1, execution_id="e")
                await admission.verify_batch(tx, "r", selected)
            assert work.statements <= 20
            assert await admission.available(tx, offered) == offered[128:]
            encoded = await DataConverter.default.encode([selected])
            print(f"inputs={len(selected)} {work} bytes={sum(p.ByteSize() for p in encoded)}")


async def test_partial_update_aborts_the_entire_writer_even_if_caught():
    from dataclasses import replace
    from actant.runtime.interfaces.receipts import Receipt, replace_many

    async with postgres_stores("partial_" + uuid4().hex) as stores:
        original = [Receipt("input", str(i), {"index": i}, position=i) for i in range(2)]
        async with stores.thread_transaction("a", "t") as tx:
            for row in original:
                await tx.receipts.put(row)
        with pytest.raises(RuntimeError, match="transaction"):
            async with stores.thread_transaction("a", "t") as tx:
                await tx.receipts.put(replace(original[1], state="withdrawn"))
                changes = [(r, replace(r, state="claimed")) for r in original]
                with pytest.raises(ValueError, match="changed"):
                    await replace_many(tx.receipts, changes)
        async with stores.thread_transaction("a", "t") as tx:
            assert await tx.receipts.ordered("input") == original
