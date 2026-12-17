"""A keyed message sent twice to a running thread is taken once.

The run is parked on a tool that awaits a person, so the first keyed message is still
queued, not yet on the transcript, when the second arrives: the case a sender that runs
again (a retried activity) cannot tell from a message never sent.
"""

from __future__ import annotations

import asyncio
import uuid

from temporalio.testing import WorkflowEnvironment
from temporalio.worker import Worker

from actant.llm.providers.fake import FakeLLM, FakeResponse
from actant.runtime import AgentRuntime
from actant.runtime.stores import InMemoryRuntimeStores
from actant.runtime.temporal.activities import TemporalRuntimeActivities
from actant.runtime.temporal.activities.context import ActivityContext
from actant.runtime.temporal.types import TemporalRuntimeConfig
from actant.runtime.temporal.workflow import AgentThreadWorkflow
from actant.tools.calls import ToolCallStatus
from runtime_fixtures import static_agents
from test_workflow_thread import _AGENT, _THREAD, _ApprovalTool, _agent, _tool_call, _wait_for


async def test_a_keyed_message_sent_again_while_queued_is_taken_once() -> None:
    call = _tool_call("needs_approval")
    llm = FakeLLM(
        [
            FakeResponse(tool_calls=[call]),
            FakeResponse(text="after tool"),
            FakeResponse(text="second run"),
            FakeResponse(text="never"),
        ]
    )
    agent = _agent(llm, tools=[_ApprovalTool()])
    stores = InMemoryRuntimeStores()
    activities = TemporalRuntimeActivities(
        ActivityContext(stores=stores, resolve_agent=static_agents({agent.id: agent}))
    )
    task_queue = f"test-actant-{uuid.uuid4().hex[:8]}"

    async with await WorkflowEnvironment.start_local() as env:
        async with Worker(
            env.client,
            task_queue=task_queue,
            workflows=[AgentThreadWorkflow],
            activities=activities.all,
        ):
            config = TemporalRuntimeConfig(
                task_queue=task_queue,
                address=env.client.service_client.config.target_host,
                namespace=env.client.namespace,
            )
            runtime = AgentRuntime(client=env.client, stores=stores, config=config)
            await runtime.send_message(_AGENT, _THREAD, "first")

            async def waiting() -> bool:
                try:
                    record = await stores.tool_calls.get(call.id)
                except KeyError:
                    return False
                return record.status == ToolCallStatus.WAITING

            await _wait_for(waiting)
            for _ in range(2):  # the sender ran again before the thread read it
                await runtime.send_message(_AGENT, _THREAD, "report", tag="batch", key="batch:1")
            await runtime.send_message(_AGENT, _THREAD, "other", key="batch:2")
            await runtime.resolve_tool_call(_AGENT, _THREAD, call.id, approved=True)

            handle = env.client.get_workflow_handle(
                f"{config.workflow_id_prefix}-{_AGENT}-{_THREAD}"
            )
            await asyncio.wait_for(handle.result(), timeout=20.0)

    stored = await stores.messages.list_for_thread(_AGENT, _THREAD)
    users = [m.content for m in stored if m.role == "user"]
    assert users == ["first", "report", "other"]
    assert len(llm.calls) == 3
