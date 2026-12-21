"""Restoring part of an inbox must not move an input into a different thread."""

from dataclasses import replace
from unittest.mock import AsyncMock, Mock

import pytest
from worker_fixtures import context

from actant.runtime import AgentRuntime, admission, batches
from actant.runtime.temporal.activities.runs import RunActivities
from actant.runtime.temporal.types import StartRunInput


@pytest.mark.parametrize("path", ["pickup", "wake", "recovery", "withdraw", "finish", "restore"])
async def test_changed_destination_cannot_be_used_to_rewrite_or_deliver_an_input(stores, path):
    client = Mock(start_workflow=AsyncMock(return_value=Mock(result_run_id="execution")))
    runtime = AgentRuntime(client=client, stores=stores)
    async with stores.thread_transaction("a", "t") as tx:
        receipt = await runtime.admit_message(tx, "intended", key="one")
        found = await admission.accepted_message(tx, "one")
        assert found
        offered = found[1]
    if path == "finish":
        await RunActivities(context(stores)).start_run(
            StartRunInput("a", "t", "run", 3, opening=[offered])
        )
    async with stores.thread_transaction("a", "t") as tx:
        row = await tx.receipts.get("inbox", receipt.request_id)
        assert row
        item = admission.decode(tx, row)
        changed = replace(item, settings=replace(item.settings, thread_id="other"))
        damaged = admission.encode(changed, scope=row.scope, ready_at=1)
        await tx.receipts.put(damaged)
    if path == "wake":
        with pytest.raises(ValueError):
            await runtime.dispatch_message(receipt)
    elif path == "recovery":
        assert await runtime._wake_pending(1) == 0
    else:
        async with stores.thread_transaction("a", "t") as tx:
            with pytest.raises(ValueError):
                if path == "pickup":
                    await admission.available(tx, [offered])
                elif path == "withdraw":
                    await admission.cancel_pending(tx, receipt.request_id)
                elif path == "finish":
                    await admission.finish(tx, "run", "failed", "failure")
                else:
                    batch = batches.selection("opening", "run", "run", [offered])
                    await batches.restore(tx, batch, "run", [])
    client.start_workflow.assert_not_awaited()
    async with stores.thread_transaction("a", "t") as tx:
        current = await tx.receipts.get("inbox", receipt.request_id)
        assert current and replace(current, ready_at=damaged.ready_at) == damaged
        assert not await tx.receipts.ordered("closing")


@pytest.mark.parametrize("direct", [True, False])
@pytest.mark.parametrize("damage", ["receipt", "sequence", "scope", "position", "old", "new"])
async def test_dispatch_requires_the_workflow_of_the_recorded_queue(stores, direct, damage):
    client = Mock(start_workflow=AsyncMock(return_value=Mock(result_run_id="execution")))
    runtime = AgentRuntime(client=client, stores=stores)
    async with stores.thread_transaction("a", "t") as tx:
        receipt = await runtime.admit_message(tx, "intended", key="one")
        row = await tx.receipts.get("inbox", receipt.request_id)
        head = await tx.receipts.get("sequence", "inbox")
        assert row and head
        if damage == "receipt":
            item = admission.decode(tx, row)
            await tx.receipts.put(
                admission.encode(
                    replace(item, receipt=replace(item.receipt, workflow_id="different")),
                    scope=row.scope,
                    ready_at=1,
                )
            )
        elif damage == "sequence":
            await tx.receipts.put(replace(head, data={"workflow": "different"}))
        elif damage == "scope":
            await tx.receipts.put(replace(head, scope="different"))
        elif damage == "position":
            await tx.receipts.put(replace(head, position=0))
        elif damage == "old":
            await tx.receipts.put(replace(head, scope="", data={}))
    good = damage in ("old", "new")
    if direct:
        if good:
            await runtime.dispatch_message(receipt)
        else:
            with pytest.raises(ValueError, match="route"):
                await runtime.dispatch_message(receipt)
    else:
        assert await runtime._wake_pending(1) == int(good)
    assert client.start_workflow.await_count == int(good)
    if good:
        assert client.start_workflow.await_args.kwargs["id"] == receipt.workflow_id
    else:
        async with stores.thread_transaction("a", "t") as tx:
            current = await tx.receipts.get("inbox", receipt.request_id)
            assert current and "sending" not in current.data and current.state == "accepted"


async def test_scanner_can_confirm_a_shared_queue_prefix_but_direct_sender_needs_the_same_route(
    stores,
):
    client = Mock(start_workflow=AsyncMock(return_value=Mock(result_run_id="execution")))
    owner = AgentRuntime(client=client, stores=stores)
    other = AgentRuntime(
        client=client, stores=stores, config=replace(owner.config, workflow_id_prefix="different")
    )
    async with stores.thread_transaction("a", "t") as tx:
        receipt = await owner.admit_message(tx, "intended", key="one")
    with pytest.raises(ValueError, match="route"):
        await other.dispatch_message(receipt)
    client.start_workflow.assert_not_awaited()
    assert await other._wake_pending(1) == 1
    assert client.start_workflow.await_args.kwargs["id"] == receipt.workflow_id
