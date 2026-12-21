"""An idempotent action may still be executing while its replacement sets up."""

import pytest
from test_effect_claims import create, claim
from test_execution_race import setup
from test_interrupted_effects import start_stop

from actant import tool
from actant.runtime import effects, stops, tool_effect
from actant.runtime.temporal.types import ExecuteInput
from actant.runtime.cancellation import record_cancelled
from actant.tools.calls import ToolCallStatus
from actant.tools.base import ToolResult


@pytest.mark.parametrize("prior", ["invoked", "legacy", "preparing"])
@pytest.mark.parametrize("end", ["cancel", "setup_error", "declined", "downgrade", "success"])
async def test_successful_handoff_or_external_evidence_is_required(stores, prior, end):
    record = await create(stores)
    if prior != "legacy":
        first = await claim(stores, record, safe=True)
        assert first
        if prior == "invoked":
            assert await effects.begin(stores, record, first)
    replacement = await claim(stores, record, 2, safe=True)
    assert replacement
    final = await claim(stores, record, 3, safe=True)
    assert final
    unknown = prior != "preparing" and end != "success"
    if end == "cancel":
        await start_stop(stores)
        assert await record_cancelled(stores, "a", "t")
        async with stores.thread_transaction("a", "t") as tx:
            await stops.acknowledge(tx, "run", cleanup=True, descendants=True)
            receipt = await stops.lookup(tx, "stop")
            assert receipt and receipt.state == ("unresolved" if unknown else "confirmed")
    elif end == "setup_error":
        assert await effects.finish(stores, record, final, ToolResult.fail("setup"))
    elif end == "downgrade":
        fourth = await claim(stores, record, 4, safe=False)
        if unknown:
            assert fourth is None
        else:
            assert fourth and await effects.finish(
                stores, record, fourth, ToolResult.fail("declined")
            )
    else:
        invoking = await effects.begin(stores, record, final)
        assert invoking
        result = ToolResult.ok() if end == "success" else ToolResult.fail("could not retry")
        assert await effects.finish(stores, record, invoking, result)
    current = await tool_effect(stores, "a", "t", "call")
    assert current and current.state == (
        "unresolved" if unknown else "completed" if end == "success" else "failed"
    )
    if unknown:
        saved = (await stores.tool_calls.get("call")).result
        assert (
            isinstance(saved, dict) and saved["metadata"]["operation_id"] == current.operation_id
        )


async def test_retry_safe_invocation_can_fail_after_the_effect(stores):
    submitted = []

    @tool(retry_safe=True)
    async def place() -> str:
        """Set one idempotent value."""
        submitted.append("value")
        raise TimeoutError("provider response lost")

    _, tools, _, call = await setup(stores, place, ToolCallStatus.RUNNING)
    assert (await tools.execute_tool(ExecuteInput("a", "t", "run", "call"))).status == "failed"
    current = await tool_effect(stores, "a", "t", call.id)
    assert submitted == ["value"] and current and current.state == "unresolved"
