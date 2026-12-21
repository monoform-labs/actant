"""An activity on another execution cannot clean up this owner's children or resources."""

from dataclasses import replace
from unittest.mock import AsyncMock, Mock

import pytest
from temporalio.testing import ActivityEnvironment
from worker_fixtures import context

from actant.runtime.temporal.activities import TemporalRuntimeActivities
from actant.runtime.temporal.types import (
    ApplyThreadCancellationInput,
    FinalizeRunInput,
    StartRunInput,
)
from actant.runtime.types.threads import ThreadStatus


@pytest.mark.parametrize("missing_id", [False, True])
@pytest.mark.parametrize(
    "other", ["workflow_id", "workflow_run_id", "namespace", "task_queue", "local", "control"]
)
async def test_cancellation_activity_requires_its_original_execution(stores, missing_id, other):
    children, sandboxes = AsyncMock(), AsyncMock()
    api = TemporalRuntimeActivities(context(stores, cancel_children=children, sandboxes=sandboxes))
    source = ActivityEnvironment()
    await source.run(api.runs.start_run, StartRunInput("a", "t", "r", 3))
    if missing_id:
        await source.run(api.runs.finalize_run, FinalizeRunInput("a", "t", "r", "cancelled", 0))
    before = await stores.threads.get("a", "t")
    run = await stores.runs.get("r")
    cleanup = ApplyThreadCancellationInput("a", "t", None if missing_id else "r")
    if other == "local":
        await api.threads.apply_thread_cancellation(cleanup)
    else:
        if other != "control":
            source.info = replace(source.info, **{other: "not-the-owner"})
        await source.run(api.threads.apply_thread_cancellation, cleanup)
    if other == "control":
        children.assert_awaited_once_with("t")
        sandboxes.close.assert_awaited_once_with("t")
        assert (await stores.threads.get("a", "t")).status == ThreadStatus.CANCELLED
    else:
        children.assert_not_awaited()
        sandboxes.close.assert_not_awaited()
        assert await stores.threads.get("a", "t") == before
        assert await stores.runs.get("r") == run
        async with stores.thread_transaction("a", "t") as tx:
            assert not await tx.receipts.get("closing", "r")
            if not missing_id:
                assert not await tx.receipts.get("completion", "r")


@pytest.mark.parametrize("projected", [False, True])
@pytest.mark.parametrize("evidence", ["run", "other", None])
async def test_unmanaged_activity_needs_the_matching_scheduled_turn(stores, projected, evidence):
    from temporalio.api.history.v1 import HistoryEvent
    from temporalio.converter import DataConverter

    client = Mock(data_converter=DataConverter.default)
    history = Mock(events=[])
    if evidence is not None:
        event = HistoryEvent()
        scheduled = event.activity_task_scheduled_event_attributes
        scheduled.activity_type.name = "run_turn"
        scheduled.input.payloads.extend(
            await client.data_converter.encode(
                [{"agent_id": "a", "thread_id": "t", "run_id": evidence}]
            )
        )
        history.events.append(event)
    client.get_workflow_handle.return_value.fetch_history = AsyncMock(return_value=history)
    thread = await stores.threads.get_or_create("a", "t")
    if projected:
        thread.status, thread.active_run_id = ThreadStatus.ACTIVE, "run"
        await stores.threads.update(thread)
    children, sandboxes = AsyncMock(), AsyncMock()
    api = TemporalRuntimeActivities(context(stores, cancel_children=children, sandboxes=sandboxes))
    payload = ApplyThreadCancellationInput("a", "t", "run" if projected else None)
    await ActivityEnvironment(client).run(api.threads.apply_thread_cancellation, payload)
    if projected and evidence == "run":
        children.assert_awaited_once_with("t")
        sandboxes.close.assert_awaited_once_with("t")
    else:
        assert await stores.threads.get("a", "t") == thread
        children.assert_not_awaited()
        sandboxes.close.assert_not_awaited()
        async with stores.thread_transaction("a", "t") as tx:
            assert await tx.receipts.ordered("cleanup", state="unresolved")
