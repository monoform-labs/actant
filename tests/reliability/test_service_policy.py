"""A service's routing is part of the capability, alongside the public JSON schema."""

import pytest
from test_admission_proof import requested

from actant.infra.sandbox import Endpoint, RemoteRunner
from actant.infra.sandbox.protocol import CallResponse
from actant.runtime import effects
from actant.runtime.temporal.types import AdmitInput, ExecuteInput
from actant.tools.service import ServiceTool

AFFINITY = {"Authorization": "Bearer private"}


class Place:
    async def place(self) -> str:
        return "done"


@pytest.mark.parametrize("stage", ["model", "admit", "begin"])
@pytest.mark.parametrize(
    "change", ["service", "key", "tenant", "url", "headers", "images", "none"]
)
async def test_service_authority_cannot_change_while_a_call_waits(
    stores, monkeypatch, stage, change
):
    calls = []

    async def dispatch(*args, **kwargs):
        calls.append(True)
        return CallResponse(text="done")

    async with RemoteRunner(
        Endpoint("https://unused.invalid", dict(AFFINITY)), "s", "k", {"tenant": [1]}
    ) as runner:
        monkeypatch.setattr(runner, "call", dispatch)
        place = ServiceTool(Place, "place", runner)
        _, tools = await requested(stores, place)

        def replace_target():
            if change == "service":
                runner.service = "other"
            if change == "key":
                runner.key = "other"
            if change == "tenant":
                runner.init["tenant"] = [True]
            if change == "url":
                runner.endpoint = Endpoint("https://other.invalid", dict(AFFINITY))
            if change == "headers":
                runner.endpoint = Endpoint(runner.endpoint.url, {"Authorization": "Bearer other"})
            if change == "images":
                place.max_image_bytes = 1

        if stage == "model":
            replace_target()
        admitted = await tools.admit_tool(AdmitInput("a", "t", "r", "call"))
        if stage == "admit":
            replace_target()
        if stage == "begin":
            original = effects.begin

            async def intercept(*args, **kwargs):
                result = await original(*args, **kwargs)
                replace_target()
                return result

            monkeypatch.setattr(effects, "begin", intercept)

        await tools.execute_tool(ExecuteInput("a", "t", "r", "call"))
        assert calls == ([True] if change == "none" else [])
        assert (admitted.decision == "deny") == (stage == "model" and change != "none")
        async with stores.thread_transaction("a", "t") as tx:
            for kind, key in (("turn", "turn"), ("tool_admission", "call")):
                assert "private" not in str(await tx.receipts.get(kind, key))


@pytest.mark.parametrize("stage", ["validator", "after", "none"])
async def test_the_runner_can_only_receive_the_admitted_values(stores, monkeypatch, stage):
    from typing import Annotated
    from pydantic import AfterValidator

    expected = 1
    calls = []

    def validate(amount: int) -> int:
        return expected

    class Payment:
        async def place(self, amount: Annotated[int, AfterValidator(validate)]) -> str:
            return str(amount)

    async def dispatch(method, args, **kwargs):
        calls.append(args["amount"])
        return CallResponse(text="done")

    async with RemoteRunner(Endpoint("https://unused.invalid"), "s", "k") as runner:
        monkeypatch.setattr(runner, "call", dispatch)
        place = ServiceTool(Payment, "place", runner)
        _, tools = await requested(stores, place, '{"amount":1}')
        assert (await tools.admit_tool(AdmitInput("a", "t", "r", "call"))).decision == "execute"
        if stage == "validator":
            expected = 5
        if stage == "after":
            previous = effects.begin
            build = place.build
            built = []

            async def capture(*args, **kwargs):
                invocation = await build(*args, **kwargs)
                built.append(invocation)
                return invocation

            async def change(*args, **kwargs):
                result = await previous(*args, **kwargs)
                built[-1].params["amount"] = 2
                return result

            monkeypatch.setattr(place, "build", capture)
            monkeypatch.setattr(effects, "begin", change)
        outcome = await tools.execute_tool(ExecuteInput("a", "t", "r", "call"))
        assert calls == ([1] if stage == "none" else [])
        assert outcome.status == ("completed" if stage == "none" else "failed")


@pytest.mark.parametrize("local", [True, False])
@pytest.mark.parametrize("drift", [True, False])
async def test_host_receives_the_original_input_and_checks_the_same_normalization(
    stores, local, drift
):
    import asyncio
    from typing import Annotated
    from pydantic import AfterValidator
    from actant.infra.sandbox import LocalRunner, host

    calls = []

    def definition(adjust):
        class Payment:
            async def place(
                self, amount: Annotated[int, AfterValidator(lambda n: n + adjust)]
            ) -> str:
                calls.append(amount)
                return str(amount)

        return Payment

    offered = definition(1)
    served = definition(2) if drift else offered
    serving = host.Host({"s": served})
    server = await asyncio.start_server(serving.connection, "127.0.0.1", 0)
    endpoint = Endpoint(f"http://127.0.0.1:{server.sockets[0].getsockname()[1]}")
    async with server, RemoteRunner(endpoint, "s", "k") as remote:
        runner = LocalRunner(served()) if local else remote
        place = ServiceTool(offered, "place", runner)
        _, tools = await requested(stores, place, '{"amount":3}')
        assert (await tools.admit_tool(AdmitInput("a", "t", "r", "call"))).decision == "execute"
        outcome = await tools.execute_tool(ExecuteInput("a", "t", "r", "call"))
        assert calls == ([] if drift else [4])
        assert outcome.status == ("failed" if drift else "completed")
