"""Partial and obsolete identities cannot poison a valid batch or bypass claim."""

import asyncio
from dataclasses import replace
from uuid import uuid4

import pytest
from worker_fixtures import context, transcript, worker

from actant.runtime import admission
from actant.runtime.temporal.types import InboundMessage, ThreadInput
from actant.runtime.temporal.workflow import AgentThreadWorkflow


@pytest.mark.parametrize("bad", ["missing", "position", "only_position", "only_id"])
async def test_stale_wake_in_front_of_live_work(stores, bad):
    async with stores.thread_transaction("a", "t") as tx:
        await admission.accept(
            tx,
            ThreadInput("a", "t"),
            InboundMessage("real", key="real"),
            scope="q",
            workflow_id="w",
        )
        saved = await admission.accepted_message(tx, "real")
        assert saved
        valid = saved[1]
        invalid = {
            "missing": replace(valid, request_id="absent"),
            "position": replace(valid, position=2),
            "only_position": replace(valid, request_id=None),
            "only_id": replace(valid, position=None),
        }[bad]
        assert await admission.available(tx, [invalid]) == []
        legacy = InboundMessage("legacy")
        assert await admission.available(tx, [invalid, legacy, valid]) == [legacy, valid]
        assert await admission.available(tx, [replace(valid, content="changed")]) == [valid]


@pytest.mark.parametrize("request_id", [None, ""])
async def test_partial_identity_cannot_take_the_legacy_start_path(stores, request_id):
    model = context(stores)
    async with worker(model) as (runtime, _):
        invalid = InboundMessage("invalid", request_id=request_id, position=1)
        handle = await runtime.client.start_workflow(
            AgentThreadWorkflow.run,
            ThreadInput("a", "t", carry_inbox=[invalid]),
            id=uuid4().hex,
            task_queue=runtime.config.task_queue,
        )
        assert await asyncio.wait_for(handle.result(), 8) == "stopped"
    assert not await transcript(stores)
    assert not await stores.runs.list_for_thread("a", "t")
