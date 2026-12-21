"""A link can change after selection and before the walk reaches the next level."""

from dataclasses import replace
from unittest.mock import Mock

import pytest
from worker_fixtures import context

from actant.runtime import AgentRuntime, admission
from actant.runtime.cancellation import record_cancelled
from actant.runtime.temporal.activities.runs import RunActivities
from actant.runtime.temporal.types import (
    ApplyThreadCancellationInput,
    FinalizeRunInput,
    StartRunInput,
)
from test_descendant_proof import delegate


@pytest.mark.parametrize(("depth", "level"), [(1, 0), (3, 0), (3, 1), (3, 2)])
@pytest.mark.parametrize(
    "change", ["parent", "turn", "call", "lineage", "generation", "replacement", "control"]
)
async def test_detached_ancestor_blocks_an_unvisited_grandchild(
    stores, monkeypatch, depth, level: int, change
):
    runtime = AgentRuntime(client=Mock(), stores=stores)
    runs = RunActivities(context(stores))
    root = ("a", "root")
    await runs.start_run(StartRunInput(*root, "root", 3))
    parent = root
    chain = [("a", f"n{i}") for i in range(depth)]
    for node in chain:
        opening = await delegate(runtime, parent, node, "open")
        await runs.start_run(StartRunInput(*node, node[1], 3, opening=[opening]))
        parent = node
    leaf = ("a", "queued")
    await delegate(runtime, parent, leaf, "leaf")
    for node in chain:
        await runs.finalize_run(FinalizeRunInput(*node, node[1], "failed", 0))
    await record_cancelled(stores, *root, expected_run_id="root")
    original = stores.threads.list_children
    switched = False

    async def pause(at):
        nonlocal switched
        entries = await original(at)
        if at == parent[1] and not switched:
            switched = True
            first: tuple[str, str] = chain[level]
            if change == "replacement":
                await runs.start_run(StartRunInput(*first, "replacement", 3))
            elif change in ("lineage", "generation"):
                async with stores.thread_transaction(*first) as tx:
                    row = await tx.receipts.get(change, first[1])
                    assert row
                    damage = {"agent_id": "other"} if change == "lineage" else {"number": 77}
                    await tx.receipts.put(replace(row, data={**row.data, **damage}))
            elif change != "control":
                thread = await stores.threads.get(*first)
                field = {
                    "parent": "parent_thread_id",
                    "turn": "parent_turn_id",
                    "call": "parent_tool_call_id",
                }[change]
                setattr(thread, field, "other")
                await stores.threads.update(thread)
        return entries

    monkeypatch.setattr(stores.threads, "list_children", pause)
    done = await runtime._cancel_descendants(ApplyThreadCancellationInput(*root, "root"))
    assert switched
    async with stores.thread_transaction(*leaf) as tx:
        saved = await admission.accepted_message(tx, "leaf")
        assert saved and saved[0].state == ("cancelled" if change == "control" else "accepted")
        assert bool(await tx.receipts.ordered("stop")) is (change == "control")
    assert done is (change == "control")


@pytest.mark.parametrize("role", ["root", "parent"])
@pytest.mark.parametrize("kind", ["owner", "generation"])
async def test_a_broken_owner_blocks_the_path_until_repaired(stores, role, kind):
    runtime = AgentRuntime(client=Mock(), stores=stores)
    runs = RunActivities(context(stores))
    root = ("a", "root")
    parent = ("a", "parent")
    leaf = ("a", "queued")
    await runs.start_run(StartRunInput(*root, "root", 3))
    opening = await delegate(runtime, root, parent, "open")
    await runs.start_run(StartRunInput(*parent, "parent", 3, opening=[opening]))
    await delegate(runtime, parent, leaf, "pending")
    await runs.finalize_run(FinalizeRunInput(*parent, "parent", "completed", 0))
    await record_cancelled(stores, *root, expected_run_id="root")
    async with stores.thread_transaction("a", role) as tx:
        row = await tx.receipts.get(kind, "current" if kind == "owner" else role)
        assert row
        await tx.receipts.put(replace(row, data={**row.data, "number": True}))
    target = ApplyThreadCancellationInput(*root, "root")
    assert not await runtime._cancel_descendants(target)
    async with stores.thread_transaction(*leaf) as tx:
        before = await admission.accepted_message(tx, "pending")
        assert before and before[0].state == "accepted"
        assert not await tx.receipts.ordered("stop")
    async with stores.thread_transaction("a", role) as tx:
        await tx.receipts.put(row)
    assert await runtime._cancel_descendants(target)
    async with stores.thread_transaction(*leaf) as tx:
        after = await admission.accepted_message(tx, "pending")
        assert after and after[0].state == "cancelled"


@pytest.mark.parametrize("damage", ["position", "typed_number"])
async def test_parent_link_must_identify_this_opening_at_pickup_and_at_withdrawal(stores, damage):
    from actant.runtime import lineage

    runtime = AgentRuntime(client=Mock(), stores=stores)
    runs = RunActivities(context(stores))
    root = ("a", "root")
    leaf = ("a", "queued")
    await runs.start_run(StartRunInput(*root, "root", 3))
    opening = await delegate(runtime, root, leaf, "pending")
    async with stores.thread_transaction(*leaf) as tx:
        [row] = await tx.receipts.ordered("parent")
        damaged = (
            replace(row, position=9)
            if damage == "position"
            else replace(row, data={**row.data, "generation": True})
        )
        await tx.receipts.put(damaged)
    with pytest.raises(lineage.LineageConflict):
        await runs.start_run(StartRunInput(*leaf, "leaf", 3, opening=[opening]))
    await record_cancelled(stores, *root, expected_run_id="root")
    target = ApplyThreadCancellationInput(*root, "root")
    assert not await runtime._cancel_descendants(target)
    async with stores.thread_transaction(*leaf) as tx:
        assert (await tx.threads.get(*leaf)).active_run_id is None
        assert not await tx.receipts.ordered("stop")
        await tx.receipts.put(row)
    assert await runtime._cancel_descendants(target)
