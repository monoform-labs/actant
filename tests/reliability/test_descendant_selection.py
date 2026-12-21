"""The child's opening names one parent, even when an agent shares its name."""

from unittest.mock import Mock

import pytest
from worker_fixtures import context

from actant.runtime import AgentRuntime, SubmissionState, descendants, thread_snapshot
from actant.runtime.cancellation import record_cancelled
from actant.runtime.temporal.activities.runs import RunActivities
from actant.runtime.temporal.types import StartRunInput


@pytest.mark.parametrize("match", [False, True])
async def test_unclaimed_child_can_only_be_withdrawn_by_its_recorded_parent(stores, match):
    runtime = AgentRuntime(client=Mock(), stores=stores)
    await RunActivities(context(stores)).start_run(StartRunInput("a", "root", "owner", 3))
    parent = ("a", "root") if match else ("b", "root")
    async with stores.thread_transactions([parent, ("a", "child")]) as locked:
        request = await runtime.admit_message(
            locked["a", "child"], "work", parent_thread_id="root", parent=locked[parent]
        )
    assert await record_cancelled(stores, "a", "root", expected_run_id="owner")
    async with stores.thread_transaction("a", "root") as tx:
        root = await descendants.observe(tx, await tx.threads.get("a", "root"))
    [candidate] = await stores.threads.list_children("root")
    if match:
        rejected = await descendants.select_child(
            stores,
            root,
            root,
            candidate,
            scope="different queue",
            workflow_id=request.workflow_id,
            unique_parent=True,
        )
        assert not rejected.complete
        assert (
            await runtime.message_receipt("a", "child", request_id=request.request_id) == request
        )
    await descendants.select_child(
        stores,
        root,
        root,
        candidate,
        scope=runtime._scope,
        workflow_id=request.workflow_id,
        unique_parent=match,
    )
    result = await runtime.message_receipt("a", "child", request_id=request.request_id)
    assert result and result.state == (
        SubmissionState.CANCELLED if match else SubmissionState.ACCEPTED
    )
    async with stores.thread_transaction("a", "child") as tx:
        snapshot = await thread_snapshot(tx)
        if match:
            assert snapshot.cancellation and not snapshot.busy
            assert snapshot.cancellation.targeted_requests == (request.request_id,)
        else:
            assert snapshot.cancellation is None and snapshot.queued


async def test_legacy_name_without_unique_parent_is_unresolved(stores):
    assert await record_cancelled(stores, "a", "root")
    async with stores.thread_transaction("a", "root") as tx:
        root = await descendants.observe(tx, await tx.threads.get("a", "root"))
    child = await stores.threads.get_or_create("b", "child")
    child.parent_thread_id = "root"
    child.active_run_id = "child-run"
    await stores.threads.update(child)
    result = await descendants.select_child(
        stores, root, root, child, scope="", workflow_id="wf", unique_parent=False
    )
    assert not result.complete and not result.stop
    assert await stores.threads.get("b", "child") == child
