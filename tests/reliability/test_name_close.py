"""The application callback that can only address a workspace by name."""

import asyncio
from unittest.mock import AsyncMock

import pytest
from test_name_cleanup import ambiguous, host, lost_reply, overlap
from worker_fixtures import wait
from actant.infra.sandbox.base import SandboxSpec
from actant.infra.sandbox.store import SandboxRecord
from actant.runtime.temporal.types import ApplyThreadCancellationInput, StartRunInput


@pytest.mark.parametrize("agent", ["a", "other"])
async def test_a_name_only_close_cannot_reach_a_successor(stores, agent):
    await overlap(stores, "workspace", agent)


async def test_a_name_only_close_cannot_choose_between_agents(stores):
    await ambiguous(stores, "workspace")


async def test_a_close_with_lost_ack_needs_positive_evidence(stores):
    old = await lost_reply(stores, "workspace")
    assert (await old.runs.start_run(StartRunInput("a", "t", "next", 3))).conflict


async def test_exclude_concurrent_owners_while_a_name_only_close_is_in_flight(stores):
    entered, release = asyncio.Event(), asyncio.Event()

    async def hold(name):
        entered.set()
        await wait(release)

    callback = AsyncMock(side_effect=hold)
    old = await host(stores, callback, "workspace")
    await old.runs.start_run(StartRunInput("a", "t", "run", 3))
    request = ApplyThreadCancellationInput("a", "t", "run")
    closing = asyncio.create_task(old.threads.apply_thread_cancellation(request))
    other = SandboxRecord("t", "new", SandboxSpec(), lease_id="new")
    try:
        await wait(entered)
        assert not await stores.sandboxes.exchange(None, other)
        await old.threads.apply_thread_cancellation(request)
    finally:
        release.set()
        await closing
    assert await stores.sandboxes.exchange(None, other)
    await old.threads.apply_thread_cancellation(request)
    assert await stores.sandboxes.get("t") == other
    callback.assert_awaited_once_with("t")
