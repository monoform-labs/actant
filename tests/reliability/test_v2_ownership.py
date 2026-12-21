"""Hard termination can race with projection creation itself."""

import asyncio

import pytest
from actant.runtime.temporal.activities.runs import RunActivities
from actant.runtime.temporal.types import StartedRun, StartRunInput
from worker_fixtures import context, transcript, wait, worker
from temporalio import activity
from temporalio.client import WorkflowFailureError


@pytest.mark.parametrize("overlap", [True, False], ids=["overlap", "sequential"])
async def test_next_send_survives_terminated_start(stores, overlap):
    ctx = context(stores)
    resolve = ctx.resolve_agent
    assert resolve is not None
    gates = [asyncio.Event() for _ in range(2)]
    entered = [asyncio.Event() for _ in range(2)]
    old_done = asyncio.Event()
    start_ids = []

    async def hold(agent, thread):
        if activity.info().activity_type == "start_run" and len(start_ids) <= 2:
            which = len(start_ids) - 1
            entered[which].set()
            await wait(gates[which])
        return await resolve(agent, thread)

    ctx.resolve_agent = hold
    acts = RunActivities(ctx)

    @activity.defn(name="start_run")
    async def start_run(payload: StartRunInput) -> StartedRun:
        start_ids.append(payload.run_id)
        result = await acts.start_run(payload)
        if payload.run_id == start_ids[0]:
            old_done.set()
        return result

    async with worker(ctx, replace=[start_run]) as (_, send):
        old = await send("interrupted")
        new = None
        try:
            await wait(entered[0])
            await old.terminate(reason="worker cutover")
            assert (await old.describe()).close_time is not None
            if overlap:
                new = await send("replacement")
                await wait(entered[1])
            gates[0].set()
            await wait(old_done)
            if not overlap:
                new = await send("replacement")
                await wait(entered[1])
            assert new is not None and old.run_id != new.run_id
            gates[1].set()
            try:
                result = await asyncio.wait_for(new.result(), 15)
            except WorkflowFailureError as exc:
                result = getattr(exc.cause, "type", str(exc.cause))
        finally:
            gates[0].set()
            gates[1].set()
    assert result == "stopped"
    messages = await transcript(stores)
    thread = await stores.threads.get("a", "t")
    assert messages == [("user", "replacement"), ("assistant", "ok")]
    assert thread.active_run_id is None


@pytest.mark.parametrize("failure", ["unavailable", "forbidden", "missing", "open", "newer"])
async def test_retirement_requires_both_server_observations(monkeypatch, failure):
    from types import SimpleNamespace
    from unittest.mock import AsyncMock, Mock

    from actant.runtime.temporal.generations import Generation
    from actant.runtime.temporal.ownership import can_replace
    from temporalio.client import WorkflowExecutionStatus
    from temporalio.service import RPCError, RPCStatusCode

    owner = Generation(1, "opaque", "w", "old", StartedRun(0, 3))
    from dataclasses import replace
    from temporalio.testing import ActivityEnvironment

    env = ActivityEnvironment()
    env.info = replace(env.info, workflow_id="w", workflow_run_id="candidate")
    client = Mock()
    monkeypatch.setattr(activity, "client", lambda: client, raising=False)
    before = SimpleNamespace(
        id="w",
        run_id="old",
        status=WorkflowExecutionStatus.TERMINATED,
        close_time=None if failure == "open" else 1,
    )
    after = SimpleNamespace(
        id="w",
        run_id="newer" if failure == "newer" else "candidate",
        status=WorkflowExecutionStatus.RUNNING,
        close_time=None,
    )
    errors = {
        "missing": RPCStatusCode.NOT_FOUND,
        "forbidden": RPCStatusCode.PERMISSION_DENIED,
        "unavailable": RPCStatusCode.UNAVAILABLE,
    }
    if failure in errors:
        before = RPCError("cannot confirm previous owner", errors[failure], b"")
    client.get_workflow_handle.return_value.describe = AsyncMock(side_effect=[before, after])
    if failure == "unavailable":
        with pytest.raises(RPCError):
            await env.run(can_replace, owner)
    else:
        assert not await env.run(can_replace, owner)
