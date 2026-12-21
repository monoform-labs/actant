"""Admission and acquisition agree on the parent even if a name is reused."""

from unittest.mock import Mock

import pytest
from worker_fixtures import context

from actant.runtime import AgentRuntime, lineage
from actant.runtime.cancellation import record_cancelled
from actant.runtime.temporal.activities.runs import RunActivities
from actant.runtime.temporal.types import StartRunInput
from actant.runtime.types.threads import ThreadStatus


async def test_agent_is_required_to_resolve_ambiguous_parent(stores):
    runtime = AgentRuntime(client=Mock(), stores=stores)
    for agent in ["a", "b"]:
        await stores.threads.get_or_create(agent, "same")
    with pytest.raises(lineage.LineageConflict, match="ambiguous"):
        await runtime.send_message("c", "child", "work", parent_thread_id="same")
    with pytest.raises(KeyError):
        await stores.threads.get("c", "child")
    with pytest.raises(lineage.LineageConflict, match="changed"):
        await runtime.send_message(
            "c", "child", "work", parent_thread_id="same", parent_agent_id="b", parent_run_id="new"
        )
    with pytest.raises(KeyError):
        await stores.threads.get("c", "child")


async def test_closed_parent_cannot_issue_a_late_opening(stores):
    runtime = AgentRuntime(client=Mock(), stores=stores)
    runs = RunActivities(context(stores))
    await runs.start_run(StartRunInput("a", "parent", "owner", 2))
    keys = [("a", "parent"), ("a", "child")]
    async with stores.thread_transactions(keys) as group:
        child, parent = group[keys[1]], group[keys[0]]
        request = await runtime.admit_message(
            child,
            "message",
            key="open",
            parent_thread_id="parent",
            parent=parent,
            parent_run_id="owner",
        )
        link = await lineage.read(child, "parent", request.request_id)
        assert link == lineage.Parent("parent", "a", "owner", 1)
        row = await child.receipts.get("inbox", request.request_id)
        assert row
        from actant.runtime import admission

        message = admission.decode(child, row).message
    await runs.start_run(StartRunInput("a", "child", "child-run", 2, opening=[message]))
    async with stores.thread_transaction("a", "child") as tx:
        assert await lineage.read(tx, "lineage", "child-run") == link
    assert await record_cancelled(stores, "a", "parent", expected_run_id="owner")
    with pytest.raises(lineage.LineageConflict, match="stopped"):
        await runtime.send_message("a", "next", "late", parent_thread_id="parent")
    with pytest.raises(KeyError):
        await stores.threads.get("a", "next")
    assert (await stores.threads.get("a", "parent")).status == ThreadStatus.CANCELLED
    async with stores.thread_transactions(keys) as group:
        replay = await runtime.admit_message(
            group[keys[1]],
            "message",
            key="open",
            parent_thread_id="parent",
            parent=group[keys[0]],
            parent_run_id="owner",
        )
        assert replay.request_id == request.request_id and replay.run_id == "child-run"


async def test_independent_locks_cannot_establish_a_link(stores):
    # A stale parent view from an earlier transaction is never authority for a send.
    runtime = AgentRuntime(client=Mock(), stores=stores)
    async with stores.thread_transaction("a", "parent") as old:
        pass
    with pytest.raises(lineage.LineageConflict, match="locked"):
        async with stores.thread_transaction("a", "child") as tx:
            await runtime.admit_message(tx, "late", parent_thread_id="parent", parent=old)


@pytest.mark.parametrize(
    ("position", "data", "error"),
    [
        (3, {"thread_id": None}, "position"),
        (2, {"thread_id": "other"}, "different parent"),
        (2, {"thread_id": None, "generation": 1.0}, "invalid parent link"),
        (2, {"thread_id": None, "generation": 0}, "invalid parent generation"),
    ],
)
async def test_queued_links_are_checked_in_inbox_order(stores, position, data, error):
    from actant.runtime.interfaces.receipts import Receipt

    runtime = AgentRuntime(client=Mock(), stores=stores)
    async with stores.thread_transaction("a", "t") as tx:
        for i in range(1, 4):
            await tx.receipts.put(Receipt("inbox", str(4 - i), {}, state="accepted", position=i))
        # Missing legacy parent, then the first bad link, then a different error.
        await tx.receipts.put(Receipt("parent", "1", {}, position=3))
        await tx.receipts.put(Receipt("parent", "2", data, position=position))
        with pytest.raises(lineage.LineageConflict, match=error):
            await runtime.admit_message(tx, "another", key="next")


async def test_mixed_writer_and_restored_links_always_use_committed_evidence(stores):
    from actant.runtime.interfaces.receipts import Receipt

    runtime = AgentRuntime(client=Mock(), stores=stores)
    async with stores.thread_transaction("a", "t") as tx:
        first = await runtime.admit_message(tx, "first", key="first")
        link = await tx.receipts.get("parent", first.request_id)
        assert link is not None
        # An older writer omitted the optional fields. A noncanonical link still decodes.
        await tx.receipts.put(Receipt("parent", first.request_id, {"thread_id": None}, position=1))
        await runtime.admit_message(tx, "second", key="second")
    async with stores.thread_transaction("a", "t") as tx:
        await tx.receipts.put(Receipt("parent", first.request_id, {"thread_id": "p"}, position=1))
    async with stores.thread_transaction("a", "t") as tx:
        with pytest.raises(lineage.LineageConflict, match="different parent"):
            await runtime.admit_message(tx, "third", key="third")
        await tx.receipts.put(link)
        assert (await runtime.admit_message(tx, "third", key="third")).position == 3


async def test_same_numeric_value_cannot_hide_a_damaged_generation(stores):
    from dataclasses import replace

    runtime = AgentRuntime(client=Mock(), stores=stores)
    await RunActivities(context(stores)).start_run(StartRunInput("a", "p", "owner", 2))
    async with stores.thread_transactions([("a", "p"), ("a", "child")]) as group:
        child, parent = group["a", "child"], group["a", "p"]
        first = await runtime.admit_message(
            child, "first", parent_thread_id="p", parent=parent, key="one"
        )
        link = await child.receipts.get("parent", first.request_id)
        assert link and link.data["generation"] == 1
        await child.receipts.put(replace(link, data={**link.data, "generation": 1.0}))
        with pytest.raises(lineage.InvalidLink):
            await runtime.admit_message(
                child, "second", parent_thread_id="p", parent=parent, key="two"
            )


async def test_queued_parent_check_rebinds_scope_and_parent_for_each_writer(stores):
    runtime = AgentRuntime(client=Mock(), stores=stores)
    scopes = [("a", "t", None), ("b", "t", "p"), ("a", "s", "q")]
    for agent, thread, parent in scopes:
        async with stores.thread_transaction(agent, thread) as tx:
            await runtime.admit_message(tx, "first", key="first", parent_thread_id=parent)

    # Reusing a prior decision or either half of its scope could let an
    # independent message join a queue that belongs to a different parent.
    for agent, thread, parent in scopes:
        async with stores.thread_transaction(agent, thread) as tx:
            if parent is not None:
                with pytest.raises(lineage.LineageConflict, match="different parent"):
                    await runtime.admit_message(tx, "independent", key="bad")
            second = await runtime.admit_message(tx, "next", key="next", parent_thread_id=parent)
            assert second.position == 2


async def test_only_a_definite_parent_match_can_skip_validation(stores, monkeypatch):
    from unittest.mock import AsyncMock

    runtime = AgentRuntime(client=Mock(), stores=stores)
    async with stores.thread_transaction("a", "child") as tx:
        await runtime.admit_message(tx, "one", key="one", parent_thread_id="p")
        # A truthy but unrecognized adapter response cannot prove that two parents agree.
        probe = AsyncMock(return_value="unknown")
        monkeypatch.setattr(type(tx.receipts), "queued_parents_match", probe, raising=False)
        with pytest.raises(lineage.LineageConflict, match="different parent"):
            await runtime.admit_message(tx, "two", key="two")
        probe.assert_awaited_once()
