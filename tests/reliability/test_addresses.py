"""An ambiguous separator must never connect an inbox to another workflow."""

import asyncio
from dataclasses import replace
from itertools import product
from unittest.mock import AsyncMock, Mock

import pytest
from runtime_fixtures import static_agents
from temporalio.client import WorkflowFailureError
from temporalio.exceptions import CancelledError
from test_workflow_thread import _ApprovalTool, _tool_call
from worker_fixtures import PausedModel, context, wait, worker

from actant import AgentDefinition
from actant.llm.providers.fake import FakeLLM, FakeResponse
from actant.runtime import AgentRuntime, TemporalRuntimeConfig, resolutions
from actant.runtime.exceptions import ToolCallNotFoundError
from actant.runtime.stores import InMemoryRuntimeStores
from actant.runtime.temporal.activities import ActivityContext
from actant.runtime.temporal.types import InboundMessage, ThreadInput
from actant.runtime.temporal.workflow import AgentThreadWorkflow
from actant.tools import ToolRegistry


def test_variable_length_components_and_summary_workflows_are_disjoint():
    ids: set[str] = set()
    names = ("a", "b", "a-b", "b-c", "c", "summary", "c-summary", "a.b", "a_b", "日-文")
    for prefix in ("actant-thread", "actant", "actant-thread-a", "actant-thread-a-b"):
        rt = AgentRuntime(
            client=Mock(),
            stores=InMemoryRuntimeStores(),
            config=TemporalRuntimeConfig(workflow_id_prefix=prefix),
        )
        for agent, thread in product(names, repeat=2):
            target = rt._workflow_id(agent, thread)
            assert target not in ids, (prefix, agent, thread, target)
            ids.add(target)
    assert not {f"{name}-summary" for name in ids} & ids
    assert "actant-thread-a-b" in ids


async def test_same_key_and_ambiguous_address_while_the_first_model_is_running(stores):
    first, second = ("a-b", "c"), ("a", "b-c")
    llms = {item: PausedModel(1) for item in (first, second)}
    agents = {
        agent: AgentDefinition(
            id=agent, name="agent", persona="", tools=ToolRegistry([]), llm=llms[agent, thread]
        )
        for agent, thread in (first, second)
    }
    context = ActivityContext(stores=stores, resolve_agent=static_agents(agents))
    async with worker(context) as (runtime, _):
        one = await runtime.submit_message(*first, "one", key="same")
        try:
            await wait(llms[first].entered[0])
            two = await runtime.submit_message(*second, "two", key="same")
            assert one.workflow_id != two.workflow_id
            assert one.execution_id != two.execution_id
            await wait(llms[second].entered[0])
        finally:
            for model in llms.values():
                model.release_all()
            await asyncio.wait_for(
                runtime.client.get_workflow_handle(one.workflow_id).result(), 10
            )
        await asyncio.wait_for(runtime.client.get_workflow_handle(two.workflow_id).result(), 10)
        for pair, text in ((first, "one"), (second, "two")):
            rows = await stores.messages.list_for_thread(*pair)
            assert [m.content for m in rows if m.role == "user"] == [text]


async def test_drain_an_old_address_before_the_first_encoded_send(stores):
    identity = "a", "old-name"
    model = PausedModel(2)
    async with worker(context(stores, model)) as (runtime, _):
        legacy = "actant-thread-a-old-name"
        handle = await runtime.client.start_workflow(
            AgentThreadWorkflow.run,
            ThreadInput(*identity, carry_inbox=[InboundMessage("old")]),
            id=legacy,
            task_queue=runtime.config.task_queue,
        )
        try:
            await wait(model.entered[0])
            with pytest.raises(ValueError, match="workflow"):
                await runtime.submit_message(*identity, "cannot start yet", key="retry")
            assert await runtime.message_receipt(*identity, key="retry") is None
            stopped = await runtime.cancel_thread(*identity, operation_id="drain")
            assert stopped.workflow_id == legacy
            assert stopped.execution_id == handle.result_run_id
        finally:
            model.release_all()
        try:
            assert await asyncio.wait_for(handle.result(), 12) == "cancelled"
        except WorkflowFailureError as exc:
            assert isinstance(exc.cause, CancelledError)
        assert (await stores.threads.get(*identity)).active_run_id is None
        new = await runtime.submit_message(*identity, "new", key="retry")
        assert new.workflow_id != legacy
        await asyncio.wait_for(runtime.client.get_workflow_handle(new.workflow_id).result(), 10)
        repeated = await runtime.cancel_thread(*identity, operation_id="drain")
        assert repeated.run_id == stopped.run_id and repeated.workflow_id == legacy
        assert len(model.calls) == 2


@pytest.mark.parametrize("proof", ["stored", "queried"])
async def test_human_answer_targets_the_recorded_legacy_execution(stores, monkeypatch, proof):
    thread = "old-name"
    call = _tool_call("needs_approval")
    model = FakeLLM([FakeResponse(tool_calls=[call]), FakeResponse(text="answered")])
    async with worker(context(stores, model, tools=[_ApprovalTool()])) as (runtime, _):
        legacy = "actant-thread-a-old-name"
        handle = await runtime.client.start_workflow(
            AgentThreadWorkflow.run,
            ThreadInput("a", thread, carry_inbox=[InboundMessage("ask")]),
            id=legacy,
            task_queue=runtime.config.task_queue,
        )
        async with asyncio.timeout(10):
            while not await runtime.thread("a", thread).waiting_tools():
                await asyncio.sleep(0.02)
        if proof == "queried":
            monkeypatch.setattr(resolutions, "current", AsyncMock(return_value=None))
        other = AgentRuntime(
            client=runtime.client,
            stores=stores,
            config=replace(runtime.config, task_queue="another"),
        )
        with pytest.raises(ToolCallNotFoundError):
            await other.resolve_tool_call("a", thread, call.id, approved=False)
        await runtime.resolve_tool_call("a", thread, call.id, approved=True)
        assert await asyncio.wait_for(handle.result(), 10) == "stopped"
        row = await stores.tool_calls.get(call.id)
        assert isinstance(row.result, dict) and row.result["result"]["approved"] is True


@pytest.mark.parametrize("change", ("task_queue", "namespace", "workflow_id_prefix"))
async def test_before_a_worker_claims_the_inbox_its_route_cannot_change(stores, change):
    config = TemporalRuntimeConfig()
    runtime = AgentRuntime(client=Mock(), stores=stores, config=config)
    other = AgentRuntime(client=Mock(), stores=stores, config=replace(config, **{change: "other"}))
    async with stores.thread_transaction("a", "t") as tx:
        first = await runtime.admit_message(tx, "one", key="first")
    with pytest.raises(ValueError, match="route"):
        async with stores.thread_transaction("a", "t") as tx:
            await other.admit_message(tx, "two", key="second")
    assert await runtime.message_receipt("a", "t", key="second") is None
    await runtime.cancel_thread("a", "t", request_id=first.request_id)
    async with stores.thread_transaction("a", "t") as tx:
        receipt = await other.admit_message(tx, "two", key="second")
        assert receipt.position == 2


async def test_wrong_queue_receives_the_wake_but_cannot_consume_the_accepted_message(stores):
    from temporalio.testing import WorkflowEnvironment
    from temporalio.worker import Worker

    from actant.runtime.admission import decode
    from actant.runtime.temporal.activities import TemporalRuntimeActivities

    config = TemporalRuntimeConfig(task_queue="correct")
    async with await WorkflowEnvironment.start_local() as env:
        runtime = AgentRuntime(client=env.client, stores=stores, config=config)
        async with stores.thread_transaction("a", "t") as tx:
            request = await runtime.admit_message(tx, "mine", key="key")
            row = await tx.receipts.get("inbox", request.request_id)
            assert row
            wake = decode(tx, row).message
        async with Worker(
            env.client,
            task_queue="wrong",
            workflows=[AgentThreadWorkflow],
            activities=TemporalRuntimeActivities(context(stores)).all,
        ):
            handle = await env.client.start_workflow(
                AgentThreadWorkflow.run,
                ThreadInput("a", "t", carry_inbox=[wake]),
                id=request.workflow_id,
                task_queue="wrong",
            )
            await asyncio.wait_for(handle.result(), 10)
        assert not await stores.runs.list_for_thread("a", "t")
        assert await runtime.message_receipt("a", "t", key="key") == request
        async with Worker(
            env.client,
            task_queue="correct",
            workflows=[AgentThreadWorkflow],
            activities=TemporalRuntimeActivities(context(stores)).all,
        ):
            await runtime.dispatch_message(request)
            await asyncio.wait_for(
                env.client.get_workflow_handle(request.workflow_id).result(), 10
            )
        assert len(await stores.runs.list_for_thread("a", "t")) == 1
