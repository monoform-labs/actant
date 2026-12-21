"""A reply lost after admission can only be recovered from the same durable operation."""

from dataclasses import replace
from unittest.mock import Mock

import pytest

from actant.runtime import AgentRuntime, TemporalRuntimeConfig, admission


@pytest.mark.parametrize("changed", ["namespace", "queue", "workflow"])
async def test_message_readback_requires_the_original_route(stores, changed):
    rt = AgentRuntime(client=Mock(namespace="home"), stores=stores)
    other = AgentRuntime(
        client=Mock(namespace="away" if changed == "namespace" else "home"),
        stores=stores,
        config=TemporalRuntimeConfig(
            task_queue="other" if changed == "queue" else rt.config.task_queue,
            workflow_id_prefix="other" if changed == "workflow" else rt.config.workflow_id_prefix,
        ),
    )
    async with stores.thread_transaction("a", "t") as tx:
        first = await rt.admit_message(tx, "first", key="k")
    with pytest.raises(ValueError):
        await other.message_receipt("a", "t", key="k")
    with pytest.raises(ValueError):
        await other.message_receipt("a", "t", request_id=first.request_id)
    assert await rt.message_receipt("a", "t", key="k") == first


@pytest.mark.parametrize("damaged", ["key", "absent", "other_thread", "position"])
async def test_partial_restore_cannot_verify_the_wrong_envelope(stores, damaged):
    rt = AgentRuntime(client=Mock(), stores=stores)
    async with stores.thread_transaction("a", "t") as tx:
        original = await rt.admit_message(tx, "first", key="one")
        row = await tx.receipts.get("inbox", original.request_id)
        assert row
        item = admission.decode(tx, row)
        if damaged == "other_thread":
            item = replace(item, settings=replace(item.settings, thread_id="other"))
        elif damaged == "position":
            item = replace(item, message=replace(item.message, position=2))
        else:
            item = replace(
                item, message=replace(item.message, key=None if damaged == "absent" else "two")
            )
        await tx.receipts.put(admission.encode(item, scope=row.scope))
    with pytest.raises(ValueError, match="inconsistent"):
        await rt.message_receipt("a", "t", key="one")
    async with stores.thread_transaction("a", "t") as tx:
        with pytest.raises(ValueError, match="inconsistent"):
            await admission.accepted_message(tx, "one")
        with pytest.raises(ValueError, match="inconsistent"):
            await rt.admit_message(tx, "first", key="one")
