"""Do not confuse a closed run projection with proof the external work stopped."""

import asyncio

from worker_fixtures import context, wait

from actant import tool
from actant.runtime import effects, stops
from actant.runtime.cancellation import record_cancelled
from actant.runtime.temporal.activities import TemporalRuntimeActivities
from actant.runtime.temporal.types import ExecuteInput, StartRunInput
from actant.tools.calls import ToolCallRecord, ToolCallStatus


async def start_stop(stores):
    async with stores.thread_transaction("a", "t") as tx:
        return await stops.select(
            tx, operation_id="stop", request_id=None, workflow_id="wf", scope=""
        )


async def interrupted(stores):
    entered, release = asyncio.Event(), asyncio.Event()
    invoked = []

    @tool
    async def place() -> str:
        """Submit an order."""
        invoked.append(1)
        entered.set()
        await wait(release)
        return "sent"

    acts = TemporalRuntimeActivities(context(stores, tools=[place]))
    await acts.runs.start_run(StartRunInput("a", "t", "run", 3))
    record = ToolCallRecord(
        "call", "group", "run", "a", "t", "turn", 1, place.name, {}, ToolCallStatus.RUNNING
    )
    await stores.tool_calls.save(record)
    payload = ExecuteInput("a", "t", "run", "call")
    task = asyncio.create_task(acts.tools.execute_tool(payload))
    try:
        await wait(entered)
        stop = await start_stop(stores)
        assert await record_cancelled(stores, "a", "t", expected_run_id=stop.run_id)
        async with stores.thread_transaction("a", "t") as tx:
            await stops.acknowledge(tx, stop.run_id, cleanup=True, descendants=True)
            current = await stops.lookup(tx, "stop")
            assert current and current.state == stops.CancellationState.UNRESOLVED
            assert current.unresolved_calls == ("call",)
            assert (await stops.claim(tx, "stop", scope="")) == (current, False)
        saved = await stores.tool_calls.get("call")
    finally:
        release.set()
        assert (await task).status == "failed"
    assert await stores.tool_calls.get("call") == saved
    assert invoked == [1]
    return saved


async def test_stop_cannot_confirm_an_inflight_invocation(stores):
    record = await interrupted(stores)
    assert isinstance(record.result, dict)
    assert record.result["metadata"] == {
        "effect": "unresolved",
        "operation_id": effects.operation_id(record),
    }
    async with stores.thread_transaction("a", "t") as tx:
        assert await effects.unresolved(tx, "run") == ("call",)
        assert await effects.unresolved(tx, "other") == ()


async def test_old_worker_may_have_invoked_without_a_claim(stores):
    thread = await stores.threads.get_or_create("a", "t")
    await stores.runs.create("a", "t", run_id="run", max_turns=1)
    thread.active_run_id = "run"
    await stores.threads.update(thread)
    record = ToolCallRecord(
        "call", "group", "run", "a", "t", "turn", 1, "legacy", {}, ToolCallStatus.RUNNING
    )
    await stores.tool_calls.save(record)
    await record_cancelled(stores, "a", "t")
    async with stores.thread_transaction("a", "t") as tx:
        assert await effects.unresolved(tx, "run") == ("call",)


async def test_reconcile_only_from_provider_evidence_even_after_a_new_owner(stores):
    import pytest
    from actant.runtime import reconcile_tool_effect, tool_effect

    saved = await interrupted(stores)
    assert await tool_effect(stores, "other", "t", "call") is None
    before = await tool_effect(stores, "a", "t", "call")
    assert before and before.state == effects.EffectState.UNRESOLVED
    acts = TemporalRuntimeActivities(context(stores))
    await acts.runs.start_run(StartRunInput("a", "t", "new", 3))

    async def verdict(key=before.operation_id, applied=True, evidence="audit/123"):
        return await reconcile_tool_effect(
            stores, "a", "t", "call", operation_id=key, applied=applied, evidence=evidence
        )

    with pytest.raises(KeyError):
        await verdict(key="wrong")
    with pytest.raises(ValueError):
        await verdict(evidence=" ")
    assert await tool_effect(stores, "a", "t", "call") == before
    after = await verdict()
    assert after.applied and after.evidence == "audit/123"
    assert after.state == effects.EffectState.RECONCILED and await verdict() == after
    with pytest.raises(ValueError):
        await verdict(applied=False)
    async with stores.thread_transaction("a", "t") as tx:
        current = await stops.lookup(tx, "stop")
        assert current and current.state == stops.CancellationState.CONFIRMED
        assert not current.unresolved_calls
        assert (await tx.threads.get("a", "t")).active_run_id == "new"
        assert await tx.tool_calls.get("call") == saved
