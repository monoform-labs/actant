"""Stop or change owners between each pair of application callbacks."""

from unittest.mock import AsyncMock

import pytest
from test_tool_authority import request, status
from test_turn_authority import displace
from worker_fixtures import context

from actant import tool
from actant.runtime import effects, stops
from actant.runtime.temporal.activities import TemporalRuntimeActivities
from actant.runtime.temporal.types import StartRunInput
from actant.tools.calls import ToolCallRecord


async def select(stores):
    async with stores.thread_transaction("a", "t") as tx:
        await stops.select(tx, operation_id="stop", request_id=None, workflow_id="wf", scope="")


PATHS = {
    "admit": ["before", "resolver", "sandbox", "builder", "policy"],
    "execute": ["before", "resolver", "sandbox", "builder", "effect"],
    "resolve": ["before", "resolver", "sandbox", "effect"],
}


@pytest.mark.parametrize(
    "stage,boundary", [(stage, step) for stage, steps in PATHS.items() for step in steps]
)
@pytest.mark.parametrize("loss", ["owner", "stop"])
async def test_setup_may_not_cross_a_loss_of_authority(stores, monkeypatch, stage, boundary, loss):
    trace = []

    async def cross(name):
        trace.append(name)
        if boundary == name:
            if loss == "stop":
                await select(stores)
            else:
                await displace(stores, current=True)

    @tool(approval="Approve" if stage == "resolve" else None)
    async def place() -> str:
        """Run the authorized action once."""
        await cross("effect")
        return "submitted"

    place.needs_sandbox = True
    sink = AsyncMock()
    ctx = context(stores, tools=[place], event_sink=sink)
    acts = TemporalRuntimeActivities(ctx)
    await acts.runs.start_run(StartRunInput("a", "t", "r", 3))
    record = ToolCallRecord("call", "group", "r", "a", "t", "turn", 1, "place", {}, status(stage))
    await stores.tool_calls.save(record)
    sink.reset_mock()
    agent = await ctx.agent("a", "t")

    async def resolve(*args):
        await cross("resolver")
        return agent

    async def sandbox(*args, **kwargs):
        await cross("sandbox")
        return object(), None

    original = place.build

    async def build(*args):
        await cross("builder")
        return await original(*args)

    check = place.can_execute

    async def policy(*args):
        await cross("policy")
        return await check(*args)

    monkeypatch.setattr(ctx, "resolve_agent", resolve)
    monkeypatch.setattr(ctx, "borrow_sandbox", sandbox)
    monkeypatch.setattr(place, "build", build)
    monkeypatch.setattr(place, "can_execute", policy)
    await cross("before")
    await getattr(acts.tools, stage + "_tool")(request(stage))
    assert trace == PATHS[stage][: PATHS[stage].index(boundary) + 1]
    saved = await stores.tool_calls.get("call")
    async with stores.thread_transaction("a", "t") as tx:
        effect = await effects.lookup(tx, "call")
    if boundary == "effect" and loss == "stop":
        # Stop selection alone cannot erase a returned result.
        assert saved.status == "completed" and effect and effect.state == "completed"
        return
    assert saved == record
    sink.publish.assert_not_awaited()
    if boundary != "effect":
        assert effect is None or effect.state == "preparing"
