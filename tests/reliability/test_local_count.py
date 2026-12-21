"""A failed or held attempt cannot count as a committed local turn."""

import pytest
from test_workflow_thread import _EchoTool, _tool_call
from worker_fixtures import context

from actant.llm.providers.fake import FakeLLM, FakeResponse
from actant.runtime.local import LocalThreadRuntime
from actant.runtime.temporal.generations import current
from actant.runtime.temporal.types import InboundMessage, ThreadInput


@pytest.mark.parametrize("prior", [False, True])
@pytest.mark.parametrize("fail", ["first", "second", "hold", "never"])
async def test_local_result_tracks_only_committed_turns(stores, prior, fail):
    responses = [FakeResponse(text="prior")] if prior else []
    if fail == "second":
        responses.append(FakeResponse(tool_calls=[_tool_call("echo")]))
    if fail == "never":
        responses.append(FakeResponse(text="ok"))
    model = FakeLLM(responses)
    ctx = context(stores, model, [_EchoTool()])
    runtime = LocalThreadRuntime(ctx)
    payload = ThreadInput("a", "t")
    if prior:
        previous = await runtime.run(payload, [InboundMessage("prior")])
        assert previous.turn_count == 1
    if fail == "hold":

        async def gate(turn):
            return "out of credit"

        ctx.turn_gate = gate
    result = await runtime.run(payload, [InboundMessage("new")])
    async with stores.thread_transaction("a", "t") as tx:
        owner = await current(tx)
        assert owner
        run = await tx.runs.get(owner.run_id)
    thread = await stores.threads.get("a", "t")
    charge = int(fail in {"second", "never"})
    assert result.outcome == {"hold": "exhausted", "never": "completed"}.get(fail, "failed")
    assert run.turn_count == charge
    assert result.turn_count == thread.turn_count == int(prior) + charge
