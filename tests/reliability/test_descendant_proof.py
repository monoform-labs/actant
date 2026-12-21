"""A parent can finish only after the actual owner's obligations have settled."""

from unittest.mock import Mock

import pytest
from worker_fixtures import context

from actant.runtime import AgentRuntime, admission, resources, stops
from actant.runtime.cancellation import record_cancelled
from actant.runtime.interfaces.receipts import Due
from actant.runtime.temporal.activities.runs import RunActivities
from actant.runtime.temporal.activities.threads import ThreadActivities
from actant.runtime.temporal.types import ApplyThreadCancellationInput, StartRunInput


async def delegate(runtime, parent, child, key):
    async with runtime.stores.thread_transactions([parent, child]) as group:
        await runtime.admit_message(
            group[child], key, key=key, parent=group[parent], parent_thread_id=parent[1]
        )
        saved = await admission.accepted_message(group[child], key)
        assert saved
        return saved[1]


@pytest.mark.parametrize("api", [False, True])
@pytest.mark.parametrize("release_first", [False, True])
async def test_a_separately_cancelled_child_is_not_yet_clean(stores, api, release_first):
    ctx = context(stores)
    client = Mock()
    runtime = AgentRuntime(client=client, stores=stores)
    runs = RunActivities(ctx)
    await runs.start_run(StartRunInput("a", "root", "r", 3))
    child = ("a", "child")
    opening = await delegate(runtime, ("a", "root"), child, "work")
    await runs.start_run(StartRunInput(*child, "c", 3, opening=[opening]))
    if api:
        async with stores.thread_transaction(*child) as tx:
            await stops.select(
                tx,
                operation_id="human-stop",
                request_id=None,
                scope=runtime._scope,
                workflow_id=runtime._workflow_id(*child),
            )
    await record_cancelled(stores, *child, expected_run_id="c")
    if release_first:
        assert await resources.retire(stores, None, Due(*child, "c"))
    await record_cancelled(stores, "a", "root", expected_run_id="r")
    root = ApplyThreadCancellationInput("a", "root", "r")
    assert not await runtime._cancel_descendants(root)
    await ThreadActivities(ctx).release_resources(
        ApplyThreadCancellationInput(*child, "c"), descendants=True
    )
    assert await runtime._cancel_descendants(root)
    client.get_workflow_handle.assert_not_called()


@pytest.mark.parametrize("reverse", [True, False])
async def test_each_parent_can_own_a_different_stage_of_the_same_child(
    stores, monkeypatch, reverse
):
    from dataclasses import replace
    from runtime_fixtures import static_agents
    from actant.runtime.temporal.types import FinalizeRunInput

    ctx = context(stores)
    agent = await ctx.agent("a", "root")
    ctx.resolve_agent = static_agents({k: replace(agent, id=k) for k in ("a", "b", "c")})
    runtime = AgentRuntime(client=Mock(), stores=stores)
    runs = RunActivities(ctx)
    root = ("a", "root")
    parents = [("b", "shared"), ("c", "shared")]
    child = ("a", "child")
    await runs.start_run(StartRunInput(*root, "r", 3))
    for name in parents:
        brief = await delegate(runtime, root, name, "agent")
        await runs.start_run(StartRunInput(*name, name[0], 3, opening=[brief]))
    first = await delegate(runtime, parents[0], child, "first")
    await runs.start_run(StartRunInput(*child, "first", 3, opening=[first]))
    # Before a new opening for the other parent the first run ended without an answer.
    await runs.finalize_run(FinalizeRunInput(*child, "first", "failed", 0))
    second = await delegate(runtime, parents[1], child, "second")
    for name in parents:
        await record_cancelled(stores, *name, expected_run_id=name[0])
        await ThreadActivities(ctx).release_resources(
            ApplyThreadCancellationInput(*name, name[0]), descendants=True
        )
    await record_cancelled(stores, *root, expected_run_id="r")
    original = stores.threads.list_children

    async def ordered(name):
        return sorted(await original(name), key=lambda t: t.agent_id, reverse=reverse)

    monkeypatch.setattr(stores.threads, "list_children", ordered)
    target = ApplyThreadCancellationInput(*root, "r")
    finished = await runtime._cancel_descendants(target)
    async with stores.thread_transaction(*child) as tx:
        assert not await admission.available(tx, [second]), (
            f"missed second parent with complete={finished}"
        )
        previous = await admission.accepted_message(tx, "first")
        current = await admission.accepted_message(tx, "second")
        assert previous and previous[0].state == "failed"
        assert current and current[0].state == "cancelled"
    # Withdrawal can change an earlier status observation and require another observation.
    assert await runtime._cancel_descendants(target)


@pytest.mark.parametrize("stage", ["pending", "active", "finished"])
@pytest.mark.parametrize("changed", ["generation", "run_id", "position", "missing", "independent"])
async def test_an_unprovable_link_is_incomplete_not_unrelated(stores, stage, changed):
    from actant.runtime.temporal.types import FinalizeRunInput
    from dataclasses import replace

    runs = RunActivities(context(stores))
    runtime = AgentRuntime(client=Mock(), stores=stores)
    root = ("a", "root")
    child = ("a", "child")
    await runs.start_run(StartRunInput(*root, "r", 4))
    brief = await delegate(runtime, root, child, "brief")
    if stage != "pending":
        await runs.start_run(StartRunInput(*child, "c", 3, opening=[brief]))
        if stage == "finished":
            await runs.finalize_run(FinalizeRunInput(*child, "c", "failed", 0))
    async with stores.thread_transaction(*child) as tx:
        kind, key = ("lineage", "c") if stage != "pending" else ("parent", brief.request_id)
        assert key
        row = await tx.receipts.get(kind, key)
        assert row
        if changed == "position":
            broken = replace(row, position=row.position + 1)
        else:
            fields = {
                "generation": {"generation": 2},
                "run_id": {"run_id": "wrong"},
                "missing": {"run_id": None, "generation": None},
                "independent": {"agent_id": "other"},
            }[changed]
            broken = replace(row, data={**row.data, **fields})
        await tx.receipts.put(broken)
    await record_cancelled(stores, *root, expected_run_id="r")
    done = await runtime._cancel_descendants(ApplyThreadCancellationInput(*root, "r"))
    async with stores.thread_transaction(*child) as tx:
        assert not await tx.receipts.ordered("stop")
        assert not await tx.receipts.get("closing", "c")
        saved = await admission.accepted_message(tx, "brief")
        assert (
            saved
            and saved[0].state
            == {"active": "claimed", "pending": "accepted", "finished": "failed"}[stage]
        )
    assert done is (changed == "independent")
