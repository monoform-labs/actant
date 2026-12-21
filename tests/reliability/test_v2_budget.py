"""A gap in a previous run cannot justify charging this run another turn."""

from dataclasses import replace

import pytest
from actant.llm.messages import Message
from actant.llm.providers.fake import FakeLLM, FakeResponse
from actant.runtime.temporal.activities.runs import RunActivities
from actant.runtime.temporal.types import RunTurnInput, StartRunInput
from actant.runtime.types.threads import RunStatus
from worker_fixtures import context
from temporalio.testing import ActivityEnvironment
from test_workflow_thread import _EchoTool, _tool_call


@pytest.mark.parametrize("prior", ["retained", "missing", "intact", "explicit"])
async def test_prior_count_gap_does_not_charge_current_run(stores, prior):
    # Legacy activity payload. A previous answer has advanced the thread counter.
    # That run has either aged out or was itself missing its last run-counter write.
    await stores.threads.get_or_create("a", "t")
    if prior != "missing":
        old = await stores.runs.create("a", "t", run_id="old", max_turns=3)
        await stores.runs.update(
            replace(old, status=RunStatus.FAILED, turn_count=int(prior == "intact"))
        )
    await stores.messages.append_assistant(
        "a", "t", "old-answer", Message(role="assistant", content="old")
    )
    thread = await stores.threads.get("a", "t")
    await stores.threads.update(replace(thread, turn_count=1))
    llm = FakeLLM([FakeResponse(text="first"), FakeResponse(tool_calls=[_tool_call("echo")])])
    ctx = context(stores, llm, tools=[_EchoTool()])
    agent = replace(await ctx.agent("a", "t"), final_tools=("echo",))

    async def resolve(*args):
        return agent

    ctx.resolve_agent = resolve
    runs = RunActivities(ctx)
    await runs.start_run(StartRunInput("a", "t", "current", 3))
    payload = RunTurnInput("a", "t", "current", "turn1", 2)
    if prior == "explicit":
        payload = replace(payload, run_turn_index=1)
    await runs.run_turn(payload)
    assert (await stores.runs.get("current")).turn_count == 1
    delivery = ActivityEnvironment()
    delivery.info = replace(delivery.info, attempt=2)
    await delivery.run(runs.run_turn, payload)
    charged = (await stores.runs.get("current")).turn_count
    following = RunTurnInput("a", "t", "current", "turn2", 3)
    if prior == "explicit":
        following = replace(following, run_turn_index=2)
    await runs.run_turn(following)
    totals = (await stores.runs.get("current")).turn_count
    assert charged == 1 and totals == 2
    assert llm.allowed_tools == [(), ()]


async def test_ambiguous_legacy_charge_needs_the_workflow_ordinal(stores):
    from temporalio.exceptions import ApplicationError

    model = FakeLLM([])
    runs = RunActivities(context(stores, model))
    await runs.start_run(StartRunInput("a", "t", "run", 4))
    thread = await stores.threads.get("a", "t")
    run = await stores.runs.get("run")
    await stores.threads.update(replace(thread, turn_count=10))
    await stores.runs.update(replace(run, turn_count=1))
    await stores.messages.append_assistant(
        "a", "t", "turn", Message(role="assistant", content="already answered")
    )
    payload = RunTurnInput("a", "t", "run", "turn", 10)
    with pytest.raises(ApplicationError, match="ambiguous legacy turn budget"):
        await runs.run_turn(payload)
    assert (await stores.runs.get("run")).turn_count == 1
    await runs.run_turn(replace(payload, run_turn_index=2))
    assert (await stores.runs.get("run")).turn_count == 2
    assert not model.calls
