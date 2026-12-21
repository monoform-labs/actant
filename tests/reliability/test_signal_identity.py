"""Signal identity is verified on first poll and on replay of the same history."""

import asyncio
from dataclasses import replace
from uuid import uuid4

import pytest
from temporalio.testing import WorkflowEnvironment
from temporalio.worker import Replayer, Worker
from worker_fixtures import context

from actant.runtime import AgentRuntime, TemporalRuntimeConfig, admission
from actant.runtime.temporal.activities import TemporalRuntimeActivities
from actant.runtime.temporal.types import InboundMessage, ThreadInput
from actant.runtime.temporal.workflow import AgentThreadWorkflow


@pytest.mark.parametrize(
    "case", ["missing", "conflict", "wire", "stale-carry", "stale-signal", "cancel"]
)
async def test_buffered_signals_cannot_displace_or_hide_a_message(stores, case):
    cfg = TemporalRuntimeConfig(task_queue=uuid4().hex)
    async with await WorkflowEnvironment.start_local() as server:
        runtime = AgentRuntime(client=server.client, stores=stores, config=cfg)
        legacy = InboundMessage("original", key="same")
        stale = replace(legacy, request_id="absent", position=1)
        wake = stale
        if case != "missing":
            async with stores.thread_transaction("a", "t") as tx:
                receipt = await runtime.admit_message(
                    tx, "conflicting" if case == "conflict" else "original", key="same"
                )
                item = await admission.accepted_message(tx, "same")
                assert item
                wake = item[1]
                if case == "wire":
                    wake = replace(wake, content="changed on wire")
                elif case == "cancel":
                    await admission.cancel_pending(tx, receipt.request_id)

        carry = [stale if case == "stale-carry" else legacy]
        if case == "stale-signal":
            carry = []
        handle = await server.client.start_workflow(
            AgentThreadWorkflow.run,
            ThreadInput("a", "t", carry_inbox=carry, carry_keys=["same"] if carry else []),
            id=runtime._workflow_id("a", "t"),
            task_queue=cfg.task_queue,
        )
        if not carry:
            await handle.signal(AgentThreadWorkflow.inbound, stale)
        await handle.signal(AgentThreadWorkflow.inbound, wake)
        async with Worker(
            server.client,
            task_queue=cfg.task_queue,
            workflows=[AgentThreadWorkflow],
            activities=TemporalRuntimeActivities(context(stores)).all,
        ):
            result = await asyncio.wait_for(handle.result(), 10)
        history = await handle.fetch_history()
    await Replayer(workflows=[AgentThreadWorkflow]).replay_workflow(history)
    assert result == ("cancelled" if case == "cancel" else "stopped")
    rows = await stores.messages.list_for_thread("a", "t")
    assert [m.content for m in rows if m.role == "user"] == (
        [] if case == "cancel" else ["original"]
    )
    async with stores.thread_transaction("a", "t") as tx:
        saved = await admission.accepted_message(tx, "same")
        if case == "missing":
            assert not saved
        else:
            assert saved
            assert saved[0].state == {"conflict": "failed", "cancel": "cancelled"}.get(
                case, "completed"
            )
