"""Exercise tool retry and loss of ownership before, during and after invocation."""

import asyncio
from dataclasses import replace

import pytest
from worker_fixtures import context

from actant.runtime import effects
from actant.runtime.temporal.activities.runs import RunActivities
from actant.runtime.temporal.types import StartRunInput
from actant.tools.base import ToolResult
from actant.tools.calls import ToolCallRecord, ToolCallStatus


async def create(stores, status=ToolCallStatus.RUNNING):
    await RunActivities(context(stores)).start_run(StartRunInput("a", "t", "run", 3))
    record = ToolCallRecord("call", "group", "run", "a", "t", "turn", 1, "echo", {}, status)
    await stores.tool_calls.save(record)
    return record


async def claim(stores, record, attempt=1, safe=False):
    return await effects.claim(
        stores,
        record,
        expected=record.status,
        attempt=attempt,
        retry_safe=safe,
        interrupted="unknown",
    )


@pytest.mark.parametrize("status", [ToolCallStatus.RUNNING, ToolCallStatus.WAITING])
async def test_one_claim_per_attempt_and_setup_can_be_reassigned(stores, status):
    record = await create(stores, status)
    claims = await asyncio.gather(*(claim(stores, record) for _ in range(5)))
    [first] = [c for c in claims if c is not None]
    assert first.operation_id != effects.operation_id(replace(record, run_id="other"))
    second = await claim(stores, record, 2)
    assert second and second.operation_id == first.operation_id and second.token != first.token
    assert await effects.begin(stores, record, first) is None
    assert not await effects.finish(stores, record, second, ToolResult.ok())
    calling = await effects.begin(stores, record, second)
    assert calling
    assert await effects.begin(stores, record, second) is None
    assert not await effects.finish(stores, record, second, ToolResult.fail("stale"))
    assert await effects.finish(stores, record, calling, ToolResult.ok("winner"))
    assert not await effects.finish(stores, record, calling, ToolResult.fail("late"))
    assert (await stores.tool_calls.get(record.id)).result == {
        "result": "winner",
        "tool_call_id": record.id,
    }


@pytest.mark.parametrize(
    ("first_safe", "second_safe"), [(False, False), (True, False), (False, True), (True, True)]
)
async def test_restarting_an_invocation_requires_consistent_retry_contract(
    stores, first_safe, second_safe
):
    record = await create(stores)
    first = await claim(stores, record, safe=first_safe)
    assert first
    calling = await effects.begin(stores, record, first)
    assert calling
    second = await claim(stores, record, 2, safe=second_safe)
    assert not await effects.finish(stores, record, calling, ToolResult.ok("late"))
    if first_safe and second_safe:
        assert second and second.operation_id == calling.operation_id
        assert await effects.begin(stores, record, second)
    else:
        assert second is None
        closed = await stores.tool_calls.get(record.id)
        assert closed.status == ToolCallStatus.FAILED
        assert isinstance(closed.result, dict)
        assert closed.result["metadata"] == {
            "operation_id": first.operation_id,
            "effect": "unresolved",
        }
        async with stores.thread_transaction("a", "t") as tx:
            assert await effects.lookup(tx, record.id) == replace(
                calling, state=effects.EffectState.UNRESOLVED
            )


async def test_lost_legacy_worker_and_modified_calls_fail_closed(stores):
    record = await create(stores)
    assert await claim(stores, replace(record, args={"unexpected": 1})) is None
    assert await claim(stores, record, 2) is None
    assert (await stores.tool_calls.get(record.id)).status == ToolCallStatus.FAILED
    assert await claim(stores, record, 3, safe=True) is None
