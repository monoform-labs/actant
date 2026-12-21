"""The workflow owns the handoff once a stop has reserved an execution."""

import asyncio

import pytest
from temporalio.client import WorkflowExecutionStatus
from temporalio.worker import Replayer
from worker_fixtures import PausedModel, context, transcript, wait, worker

from actant.runtime.temporal.workflow import AgentThreadWorkflow


@pytest.mark.parametrize("stop", ["finish", "signal", "cancel"])
async def test_reserved_owner_hands_off_queued_work(stores, stop):
    model = PausedModel()
    async with worker(context(stores, model), interleave_inbox=True) as (runtime, send):
        old = await send("first")
        try:
            await wait(model.entered[0])
            owner = (await runtime.get_state("a", "t")).current_run_id
            assert owner
            reserve = AgentThreadWorkflow.prepare_cancellation
            assert not await old.execute_update(reserve, "stale")
            assert await old.execute_update(reserve, owner)
            await send("second")
            if stop == "signal":
                await old.signal(AgentThreadWorkflow.cancel_run, owner)
            elif stop == "cancel":
                await old.cancel()
            else:
                model.release[0].set()
            await wait(model.entered[1])
            assert (await old.describe()).status == WorkflowExecutionStatus.CONTINUED_AS_NEW
            model.release[1].set()
            assert await asyncio.wait_for(old.result(), 15) == "stopped"
            assert (await transcript(stores))[-2:] == [
                ("user", "second"),
                ("assistant", "reply 2"),
            ]
            await Replayer(workflows=[AgentThreadWorkflow]).replay_workflow(
                await old.fetch_history()
            )
        finally:
            model.release_all()
