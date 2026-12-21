"""A service can apply work before losing a worker or its own response."""

from dataclasses import replace

import pytest
from temporalio.testing import ActivityEnvironment
from test_local_binding import parent
from test_workflow_thread import _tool_call
from worker_fixtures import context
from test_execution_race import setup

from actant.infra.sandbox import LocalRunner, RemoteRunner, Endpoint
from actant.llm.providers.fake import FakeLLM, FakeResponse
from actant.runtime.local import LocalThreadRuntime
from actant.infra.sandbox.protocol import CallResponse
from actant.runtime import tool_effect
from actant.runtime.temporal.types import ExecuteInput, ThreadInput, InboundMessage
from actant.tools.calls import ToolCallStatus
from actant.tools.service import ServiceTool


class Place:
    def __init__(self):
        self.count = 0

    async def place(self) -> str:
        self.count += 1
        raise RuntimeError("private provider diagnostic")


class Runner:
    needs_sandbox = False
    calls = 0

    async def call(self, *args, **kwargs) -> CallResponse:
        self.calls += 1
        return CallResponse(error="lost", uncertain=True)


@pytest.mark.parametrize("local", [True, False])
async def test_partial_service_effects_need_evidence(stores, local):
    instance = Place()
    remote = Runner()
    place = ServiceTool(Place, "place", LocalRunner(instance) if local else remote)
    _, tools, _, record = await setup(stores, place, ToolCallStatus.RUNNING)
    outcome = await tools.execute_tool(ExecuteInput("a", "t", "run", record.id))
    assert outcome.status == "failed" and instance.count + remote.calls == 1
    current = await tool_effect(stores, "a", "t", record.id)
    assert current and current.state == "unresolved"
    saved = await stores.tool_calls.get(record.id)
    assert saved.result and saved.result["metadata"]["operation_id"] == current.operation_id
    assert "private provider" not in str(saved.result)


async def test_an_unrecognized_runner_cannot_repeat_an_unacknowledged_action(stores):
    runner = Runner()
    place = ServiceTool(Place, "place", runner)
    _, tools, _, record = await setup(stores, place, ToolCallStatus.RUNNING)
    retry = ActivityEnvironment()
    retry.info = replace(retry.info, attempt=2)
    await retry.run(tools.execute_tool, ExecuteInput("a", "t", "run", record.id))
    assert not runner.calls
    current = await tool_effect(stores, "a", "t", record.id)
    assert current and current.state == "unresolved"


async def test_restarted_local_host_has_no_service_call_to_observe(stores, monkeypatch):
    sent = []

    async def dispatch(*args, **kwargs):
        sent.append(True)
        return CallResponse(text="ok")

    async with RemoteRunner(Endpoint("https://unused.invalid"), "s", "k") as runner:
        monkeypatch.setattr(runner, "call", dispatch)
        place = ServiceTool(Place, "place", runner)
        call = _tool_call("place")
        model = FakeLLM([FakeResponse(tool_calls=[call]), FakeResponse(text="done")])
        local = LocalThreadRuntime(context(stores, model, [place]))
        await parent(2).run(local.run, ThreadInput("a", "t"), [InboundMessage("go")])
        assert not sent
        assert (await stores.tool_calls.get(call.id)).status == "blocked"
