"""A name-only cleanup callback must finish before a new owner can use the name."""

import asyncio
from dataclasses import replace
from unittest.mock import AsyncMock

import pytest
from worker_fixtures import context, wait

from actant.runtime.temporal.activities import TemporalRuntimeActivities
from actant.runtime.temporal.types import ApplyThreadCancellationInput, StartRunInput


async def host(stores, callback, kind="children", agent="a"):
    ctx = context(stores, cancel_children=callback if kind == "children" else None)
    if kind == "workspace":
        ctx.sandboxes = AsyncMock(close=callback)
    definition = replace(await ctx.agent("a", "t"), id=agent)
    ctx.resolve_agent = AsyncMock(return_value=definition)
    return TemporalRuntimeActivities(ctx)


async def overlap(stores, kind, agent):
    entered, release = asyncio.Event(), asyncio.Event()
    observations = []

    async def slow(name):
        entered.set()
        await wait(release)
        observations.extend(
            t.active_run_id for t in await stores.threads.list_named(name) if t.active_run_id
        )

    callback = AsyncMock(side_effect=slow)
    old = await host(stores, callback, kind)
    new = await host(stores, None, agent=agent)
    await old.runs.start_run(StartRunInput("a", "t", "run", 3))
    cleanup = ApplyThreadCancellationInput("a", "t", "run")
    closing = asyncio.create_task(old.threads.apply_thread_cancellation(cleanup))
    next_run = StartRunInput(agent, "t", "next", 3)
    try:
        await wait(entered)
        # I/O outside all transactions. An unrelated reader can see the cancelled run.
        async with asyncio.timeout(3):
            async with stores.thread_transaction("a", "t") as tx:
                assert not (await tx.threads.get("a", "t")).active_run_id
            result = await new.runs.start_run(next_run)
    finally:
        release.set()
        await closing
    assert result.conflict and not observations
    assert not (await new.runs.start_run(next_run)).conflict
    assert (await stores.threads.get(agent, "t")).active_run_id == "next"
    await old.threads.apply_thread_cancellation(cleanup)
    callback.assert_awaited_once_with("t")


@pytest.mark.parametrize("agent", ["a", "other"])
async def test_a_delayed_child_hook_cannot_cancel_a_successor(stores, agent):
    await overlap(stores, "children", agent)


async def ambiguous(stores, kind):
    callback = AsyncMock()
    old = await host(stores, callback, kind)
    await old.runs.start_run(StartRunInput("a", "t", "run", 3))
    await stores.threads.get_or_create("other", "t")
    await old.threads.apply_thread_cancellation(ApplyThreadCancellationInput("a", "t", "run"))
    callback.assert_not_awaited()


async def test_refuse_a_name_only_child_hook_when_the_name_is_already_ambiguous(stores):
    await ambiguous(stores, "children")


async def lost_reply(stores, kind):
    called = AsyncMock(side_effect=[TimeoutError("lost"), None])
    old = await host(stores, called, kind)
    await old.runs.start_run(StartRunInput("a", "t", "run", 3))
    request = ApplyThreadCancellationInput("a", "t", "run")
    with pytest.raises(TimeoutError):
        await old.threads.apply_thread_cancellation(request)
    await old.threads.apply_thread_cancellation(request)
    called.assert_awaited_once_with("t")
    return old


async def test_a_lost_reply_cannot_repeat_the_child_hook(stores):
    old = await lost_reply(stores, "children")
    assert (await old.runs.start_run(StartRunInput("a", "t", "next", 3))).conflict
