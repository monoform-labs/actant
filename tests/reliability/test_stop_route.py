"""Recovery uses the original namespace, worker queue and workflow address."""

from dataclasses import replace
from unittest.mock import Mock

import pytest

from actant.runtime import AgentRuntime, TemporalRuntimeConfig, stops


@pytest.mark.parametrize("changed", ["namespace", "queue", "prefix"])
async def test_receipt_lookup_requires_the_same_route_as_selection(stores, changed):
    rt = AgentRuntime(client=Mock(namespace="home"), stores=stores)
    config = TemporalRuntimeConfig(
        task_queue="other" if changed == "queue" else rt.config.task_queue,
        workflow_id_prefix="old" if changed == "prefix" else rt.config.workflow_id_prefix,
    )
    other = AgentRuntime(
        client=Mock(namespace="there" if changed == "namespace" else "home"),
        stores=stores,
        config=config,
    )
    async with stores.thread_transaction("a-1", "t") as tx:
        await rt.admit_message(tx, "text")
    original = await rt.cancel_thread("a-1", "t", operation_id="one")
    assert original.state == stops.CancellationState.CONFIRMED
    for attempt in [other.cancel_thread, other.cancellation_receipt]:
        with pytest.raises(ValueError, match="different target"):
            await attempt("a-1", "t", operation_id="one")
    assert await rt.cancellation_receipt("a-1", "t", "one") == original
    assert await other.cancellation_receipt("a-1", "t", "absent") is None


async def test_lookup_accepts_the_original_legacy_route(stores):
    rt = AgentRuntime(client=Mock(namespace="home"), stores=stores)
    async with stores.thread_transaction("a-1", "t") as tx:
        original = await stops.save(
            tx,
            stops.CancellationReceipt(
                "a-1",
                "t",
                "one",
                rt._legacy_workflow_id("a-1", "t"),
                None,
                rt._scope,
                run_id="past",
                state=stops.CancellationState.ALREADY_FINISHED,
            ),
        )
    assert await rt.cancellation_receipt("a-1", "t", "one") == original
    assert await rt.cancel_thread("a-1", "t", operation_id="one") == original


async def test_stop_before_initial_admission_never_retargets_it(stores):
    from actant.runtime.exceptions import ThreadNotFoundError

    rt = AgentRuntime(client=Mock(namespace="home"), stores=stores)
    with pytest.raises(ThreadNotFoundError):
        await rt.cancel_thread("a", "t", operation_id="stop")
    assert await rt.cancellation_receipt("a", "t", "stop") is None
    with pytest.raises(KeyError):
        await stores.threads.get("a", "t")

    empty = await rt.cancel_known_thread("a", "t", operation_id="stop")
    assert empty.state == stops.CancellationState.UNRESOLVED
    assert empty.run_id is None and not empty.targeted_requests
    async with stores.thread_transaction("a", "t") as tx:
        first = await rt.admit_message(tx, "first", key="hello")
    assert await rt.cancellation_receipt("a", "t", "stop") == empty
    assert await rt.cancel_known_thread("a", "t", operation_id="stop") == empty
    assert await rt.cancel_thread("a", "t", operation_id="stop") == empty
    assert await rt.message_receipt("a", "t", key="hello") == first
    chosen = await rt.cancel_known_thread("a", "t", operation_id="new")
    assert chosen.state == stops.CancellationState.CONFIRMED
    assert chosen.targeted_requests == (first.request_id,)


@pytest.mark.parametrize("change", ["subject", "cleanup", "notice_position", "notice_scope"])
@pytest.mark.parametrize("action", ["read", "select", "observe", "claim"])
async def test_confirmation_requires_the_original_notice(stores, change, action):
    rt = AgentRuntime(client=Mock(namespace="home"), stores=stores)
    async with stores.thread_transaction("a", "t") as tx:
        await rt.admit_message(tx, "first")
    confirmed = await rt.cancel_thread("a", "t", operation_id="confirm")
    assert confirmed.state == stops.CancellationState.CONFIRMED
    async with stores.thread_transaction("a", "t") as tx:
        row = await tx.receipts.get("stop", "confirm")
        notice = await tx.receipts.get("stop_notice", "confirm")
        assert row and notice
        edits: dict[str, object] = (
            {"targeted_requests": ["another"]}
            if change == "subject"
            else {"cleanup_complete": False}
        )
        if change == "notice_scope":
            await tx.receipts.put(replace(notice, scope="other"))
        elif change == "notice_position":
            await tx.receipts.put(replace(notice, position=23))
        else:
            await tx.receipts.put(replace(row, data={**row.data, **edits}))
    with pytest.raises(ValueError, match="confirmation"):
        if action == "read":
            await rt.cancellation_receipt("a", "t", "confirm")
        elif action == "select":
            await rt.cancel_thread("a", "t", operation_id="confirm")
        elif action == "observe":
            await rt.observe_thread("a", "t")
        else:
            async with stores.thread_transaction("a", "t") as tx:
                await stops.claim(tx, "confirm", scope=rt._scope)
