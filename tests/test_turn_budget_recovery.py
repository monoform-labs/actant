"""The workflow's run budget survives a retry across an upgrade."""

from dataclasses import replace

import pytest
from runtime_fixtures import static_agents
from temporalio.testing import ActivityEnvironment
from test_workflow_thread import _EchoTool, _agent, _tool_call

from actant.llm.messages import Message
from actant.llm.providers.fake import FakeLLM, FakeResponse
from actant.runtime.stores import RuntimeStores
from actant.runtime.temporal.activities import ActivityContext
from actant.runtime.temporal.activities.runs import RunActivities
from actant.runtime.temporal.types import RunTurnInput, StartRunInput
from actant.runtime.types.threads import RunStatus


@pytest.mark.parametrize("previous_turns", [0, 3])
@pytest.mark.parametrize("thread_saved", [False, True])
async def test_legacy_answer_recovers_missing_counts_once(
    runtime_stores: RuntimeStores, previous_turns: int, thread_saved: bool
) -> None:
    stores = runtime_stores
    model = FakeLLM([FakeResponse(tool_calls=[_tool_call("echo")])])
    agent = replace(_agent(model, [_EchoTool()]), completion="terminal", final_tools=("echo",))
    runs = RunActivities(
        ActivityContext(stores=stores, resolve_agent=static_agents({agent.id: agent}))
    )
    if previous_turns:
        previous = await stores.runs.create(agent.id, "t", run_id="previous", max_turns=5)
        await stores.runs.update(
            replace(previous, status=RunStatus.IDLE, turn_count=previous_turns)
        )
    await runs.start_run(StartRunInput(agent.id, "t", "r", 2))
    thread = await stores.threads.get(agent.id, "t")
    await stores.threads.update(replace(thread, turn_count=previous_turns + int(thread_saved)))
    await stores.messages.append_assistant(
        agent.id, "t", "one", Message(role="assistant", content="working")
    )
    retry = ActivityEnvironment()
    original = RunTurnInput(agent.id, "t", "r", "one", previous_turns + 1)
    for attempt in (2, 3):
        retry.info = replace(retry.info, attempt=attempt)
        assert (await retry.run(runs.run_turn, original)).reminded
    assert not model.calls
    await runs.run_turn(RunTurnInput(agent.id, "t", "r", "two", previous_turns + 2))
    assert model.allowed_tools == [("echo",)]
    assert (await stores.runs.get("r")).turn_count == 2
    assert (await stores.threads.get(agent.id, "t")).turn_count == previous_turns + 2


async def test_workflow_budget_does_not_depend_on_retained_history(
    runtime_stores: RuntimeStores,
) -> None:
    stores = runtime_stores
    model = FakeLLM([FakeResponse(tool_calls=[_tool_call("echo")])])
    agent = replace(_agent(model, [_EchoTool()]), final_tools=("echo",))
    runs = RunActivities(
        ActivityContext(stores=stores, resolve_agent=static_agents({agent.id: agent}))
    )
    await runs.start_run(StartRunInput(agent.id, "t", "r", 2))
    thread = await stores.threads.get(agent.id, "t")
    await stores.threads.update(replace(thread, turn_count=10))
    await runs.run_turn(RunTurnInput(agent.id, "t", "r", "last", 11, run_turn_index=2))
    assert model.allowed_tools == [("echo",)]
    assert (await stores.runs.get("r")).turn_count == 2
    assert (await stores.threads.get(agent.id, "t")).turn_count == 11
