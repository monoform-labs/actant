"""A vanished or prematurely terminal call does not prove that its worker is done."""

from unittest.mock import AsyncMock

import pytest
from worker_fixtures import context
from test_effect_claims import create, claim
from test_interrupted_effects import start_stop

from actant.runtime import effects, stops, tool_effect, abandoned
from actant.runtime.cancellation import record_cancelled
from actant.runtime.temporal.activities.runs import RunActivities
from actant.runtime.temporal.generations import current
from actant.runtime.temporal.types import FinalizeRunInput
from actant.tools.calls import ToolCallStatus


@pytest.mark.parametrize("closing", ["cancel", "complete", "failure", "abandon"])
@pytest.mark.parametrize("projection", ["missing", "terminal", "setup"])
async def test_all_close_paths_account_for_independent_attempts(
    stores, monkeypatch, closing, projection
):
    record = await create(stores)
    attempt = await claim(stores, record)
    assert attempt
    if projection != "setup":
        assert await effects.begin(stores, record, attempt)
    if projection == "terminal":
        assert await stores.tool_calls.update_status(
            record.id, ToolCallStatus.COMPLETED, result={"result": "stale"}
        )
    else:
        monkeypatch.setattr(type(stores.tool_calls), "get_by_run", AsyncMock(return_value=[]))
    if closing == "cancel":
        await start_stop(stores)
        assert await record_cancelled(stores, "a", "t")
        async with stores.thread_transaction("a", "t") as tx:
            await stops.acknowledge(tx, "run", cleanup=True, descendants=True)
            receipt = await stops.lookup(tx, "stop")
            assert receipt and receipt.state == (
                "confirmed" if projection == "setup" else "unresolved"
            )
    elif closing == "abandon":
        async with stores.thread_transaction("a", "t") as tx:
            owner = await current(tx)
            assert owner
            assert await abandoned.retire(tx, await tx.threads.get("a", "t"), owner)
    else:
        outcome = "completed" if closing == "complete" else "failed"
        await RunActivities(context(stores)).finalize_run(
            FinalizeRunInput("a", "t", "run", outcome, 0)
        )
        assert (await stores.runs.get("run")).status == "failed"
    if projection == "terminal":
        [pair] = await stores.messages.list_for_thread("a", "t")
        assert "unresolved" in str(pair.content) and "stale" not in str(pair.content)
    saved = await tool_effect(stores, "a", "t", record.id)
    assert saved and saved.state == ("failed" if projection == "setup" else "unresolved")


@pytest.mark.parametrize("legacy", [False, True])
async def test_cannot_publish_a_result_while_its_worker_is_running(stores, legacy):
    from actant.runtime.temporal.activities.tool_groups import publish
    from actant.runtime.temporal.types import ToolGroupInput

    record = await create(stores)
    first = await claim(stores, record)
    assert first and await effects.begin(stores, record, first)
    assert await stores.tool_calls.update_status(
        record.id, ToolCallStatus.COMPLETED, result={"result": "premature"}
    )
    if legacy:
        await publish(stores, record.group_id)
    else:
        with pytest.raises(ValueError, match="incomplete"):
            await publish(stores, ToolGroupInput("a", "t", "run", "turn", "group", ["call"]))
    assert not await stores.messages.list_for_thread("a", "t")
