"""Grouped observations preserve actor boundaries and expire with the writer."""

import asyncio
from dataclasses import replace
from uuid import uuid4

import pytest
from runtime_fixtures import postgres_stores
from sql_work import measure
from worker_fixtures import context

from actant.runtime import admission, current_run_id, stops, thread_snapshot, thread_views
from actant.runtime.temporal.activities.runs import RunActivities
from actant.runtime.temporal.types import (
    FinalizeRunInput,
    InboundMessage,
    StartRunInput,
    ThreadInput,
)


async def test_history_and_proofs_match_single_reads_after_each_change(stores):
    runs = RunActivities(context(stores))
    left, right, empty = ("a", "shared"), ("b", "shared"), ("c", "other")
    await runs.start_run(StartRunInput(*left, "first", 4))
    await runs.finalize_run(FinalizeRunInput(*left, "first", "completed", 1))
    await runs.start_run(StartRunInput(*right, "second", 4))
    async with stores.thread_transactions([left, right, empty]) as group:
        writers = list(group.values())

        async def compare():
            views = await thread_views(writers)
            assert views.keys() == group.keys()
            for key, tx in group.items():
                view = views[key]
                assert view.thread == await tx.threads.get(*key)
                assert view.runs == await tx.runs.list_for_thread(*key)
                assert view.messages == await tx.messages.list_for_thread(*key)
                assert view.current_run_id == await current_run_id(tx)
                assert view.snapshot == await thread_snapshot(tx)
            return views

        await group[left].messages.append_user(*left, "one")
        await group[right].messages.append_user(*right, "other")
        await group[left].messages.append_user(*left, "two")
        first = await compare()
        assert first[left].snapshot.completion and not first[left].snapshot.busy
        assert first[right].snapshot.active and not first[empty].runs
        await admission.accept(
            group[left], ThreadInput(*left), InboundMessage("more"), scope="q", workflow_id="w"
        )
        assert (await compare())[left].snapshot.queued
        assert not first[left].snapshot.queued
        await stops.select(
            group[left], operation_id="withdraw", request_id=None, scope="q", workflow_id="w"
        )
        assert (await compare())[left].snapshot.cancellation

        row = await group[right].receipts.get("generation", "second")
        assert row
        await group[right].receipts.put(replace(row, position=2))
        assert not (await compare())[right].snapshot.owner_verified
        await group[right].receipts.put(replace(row, kind="owner", key="current", position=2))
        with pytest.raises(ValueError, match="generation"):
            await thread_views(writers)


async def test_view_rejects_stale_mixed_and_borrowed_writers(stores):
    assert await thread_views([]) == {}
    async with stores.thread_transaction("a", "t") as old:
        with pytest.raises(RuntimeError, match="owning task"):
            await asyncio.create_task(thread_views([old]))
    with pytest.raises(RuntimeError, match="transaction"):
        await thread_views([old])
    async with stores.thread_transaction("b", "t") as new:
        with pytest.raises(ValueError, match="one locked group"):
            await thread_views([old, new])
        with pytest.raises(ValueError, match="distinct"):
            await thread_views([new, new])


async def test_history_cost_is_bounded_for_32_locked_actors():
    async with postgres_stores("views_" + uuid4().hex) as stores:
        keys = [("a", str(i)) for i in range(32)]
        async with stores.thread_transactions(keys) as group:
            for key, tx in group.items():
                actor = await tx.threads.get(*key)
                actor.parent_thread_id = "p" + str(int(key[1]) % 3)
                await tx.threads.update(actor)
                await tx.messages.append_user(*key, key[1])
            with measure(stores) as work:
                views = await thread_views(list(group.values()))
            assert [views[key].messages[0].content for key in keys] == [key[1] for key in keys]
            assert work.statements <= 7
            assert work.transactions == 0
        parents = ["p0", "p1"]
        expected = {t.id for p in parents for t in await stores.threads.list_children(p)}
        children = await stores.threads.list_children_many([*parents, "p1"])
        assert len(children) == len(expected) and expected == {t.id for t in children}
