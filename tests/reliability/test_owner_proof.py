"""Positive owner evidence must agree on execution, route, status and closure."""

from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
from temporalio import activity
from temporalio.client import WorkflowExecutionStatus as Status

from actant.runtime.addresses import delivery_scope
from actant.runtime.temporal.generations import Generation
from actant.runtime.temporal.ownership import can_replace
from actant.runtime.temporal.types import StartedRun


@pytest.mark.parametrize(
    "different",
    [
        "control",
        "candidate-queue",
        "candidate-namespace",
        "prior-queue",
        "prior-namespace",
        "unknown-status",
        "prior-still-live",
        "latest-closed",
        "latest-queue",
        "latest-namespace",
    ],
)
async def test_replacement_evidence_cannot_cross_routes(monkeypatch, different):
    owner = Generation(1, "r", "w", "prior", StartedRun(0, 1), delivery_scope("n", "q"))
    info = SimpleNamespace(workflow_id="w", workflow_run_id="next", task_queue="q", namespace="n")
    prior = SimpleNamespace(
        id="w",
        run_id="prior",
        task_queue="q",
        namespace="n",
        close_time=1,
        status=Status.TERMINATED,
    )
    latest = SimpleNamespace(
        id="w",
        run_id="next",
        task_queue="q",
        namespace="n",
        close_time=None,
        status=Status.RUNNING,
    )
    if different == "prior-still-live":
        prior.status = Status.RUNNING
    elif different == "unknown-status":
        prior.status = None
    elif different == "latest-closed":
        latest.close_time = 1
    elif different != "control":
        actor, field = different.split("-")
        setattr(
            {"candidate": info, "prior": prior, "latest": latest}[actor],
            "task_queue" if field == "queue" else field,
            "other",
        )
    client = Mock()
    client.get_workflow_handle.return_value.describe = AsyncMock(side_effect=[prior, latest])
    monkeypatch.setattr(activity, "in_activity", lambda: True)
    monkeypatch.setattr(activity, "info", lambda: info)
    monkeypatch.setattr(activity, "client", lambda: client, raising=False)
    assert await can_replace(owner) == (different == "control")
    if different.startswith("candidate-"):
        client.get_workflow_handle.assert_not_called()


@pytest.mark.parametrize(
    "changed", ["workflow_id", "workflow_run_id", "task_queue", "namespace", "local"]
)
async def test_same_logical_id_does_not_grant_another_execution_a_replay(stores, changed):
    from dataclasses import replace
    from temporalio.testing import ActivityEnvironment
    from actant.runtime.temporal.activities.runs import RunActivities
    from actant.runtime.temporal.activities.threads import ThreadActivities
    from actant.runtime.temporal.types import ClaimInboxInput, InboundMessage, StartRunInput
    from worker_fixtures import context

    ctx = context(stores)
    runs = RunActivities(ctx)
    threads = ThreadActivities(ctx)
    payload = StartRunInput("a", "t", "shared", 5)
    owner = ActivityEnvironment()
    original = await owner.run(runs.start_run, payload)
    assert not original.conflict and await owner.run(runs.start_run, payload) == original
    batch = ClaimInboxInput("a", "t", "shared", "batch", [InboundMessage("legacy")])
    assert await owner.run(threads.claim_inbox, batch) == batch.messages
    if changed == "local":
        other = await runs.start_run(payload)
        seen = await threads.claim_inbox(batch)
    else:
        foreign = ActivityEnvironment()
        foreign.info = replace(owner.info, **{changed: "another"})
        other = await foreign.run(runs.start_run, payload)
        seen = await foreign.run(threads.claim_inbox, batch)
    assert other.conflict
    assert not seen
    assert await owner.run(threads.claim_inbox, batch) == batch.messages
