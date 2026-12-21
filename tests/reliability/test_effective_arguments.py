"""A validator or gate may change arguments without changing the tool's JSON schema."""

from typing import Annotated

import pytest
from pydantic import AfterValidator
from test_admission_proof import requested
from test_tool_authority import request

from actant import tool
from actant.runtime.temporal.types import AdmitInput, ExecuteInput
from actant.tools.admission import ToolDecision, ToolWaitRequest


@pytest.mark.parametrize("mode", ["approval", "automatic", "callback"])
@pytest.mark.parametrize("change", ["validator", "gate", "none"])
async def test_execute_exactly_the_arguments_selected_by_the_policy(stores, mode, change):
    value = 1
    seen = []
    validations = []

    def validate(amount: int) -> int:
        validations.append(amount)
        return value

    def prompt(args):
        if change == "gate":
            args["amount"] = 2
        return "Pay " + str(args["amount"]) + "?"

    def gate(args):
        question = prompt(args)
        if mode == "callback":
            return ToolDecision.await_human(ToolWaitRequest("request", question))
        return ToolDecision.execute()

    def resolve(args, answer):
        seen.append(args["amount"])
        return "done"

    @tool(
        approval=prompt if mode == "approval" else None,
        admission=gate if mode != "approval" else None,
        resolve=resolve if mode == "callback" else None,
    )
    async def place(amount: Annotated[int, AfterValidator(validate)] = 1) -> str:
        """Submit a payment."""
        seen.append(amount)
        return "done"

    _, tools = await requested(stores, place, '{"amount":1}')
    admitted = await tools.admit_tool(AdmitInput("a", "t", "r", "call"))
    if change == "gate":
        assert admitted.decision == "deny" and not seen
        return
    assert admitted.decision == ("execute" if mode == "automatic" else "await_human")
    assert validations == [1]
    if change == "validator":
        value = 2
    stage = "execute" if mode == "automatic" else "resolve"
    outcome = await getattr(tools, stage + "_tool")(request(stage))
    assert seen == ([1] if change == "none" else [])
    assert outcome.status == ("completed" if change == "none" else "failed")
    assert validations == [1, 1]


async def test_a_change_after_the_last_database_await_cannot_edit_validated_parameters(
    stores, monkeypatch
):
    from actant.runtime import effects

    seen = []

    @tool
    async def place(amount: int = 1) -> str:
        """Submit the payment."""
        seen.append(amount)
        return "done"

    _, tools = await requested(stores, place)
    assert (await tools.admit_tool(AdmitInput("a", "t", "r", "call"))).decision == "execute"
    before = effects.begin
    build = place.build
    last = []

    async def capture(*args, **kwargs):
        invocation = await build(*args, **kwargs)
        last.append(invocation)
        return invocation

    async def change(*args, **kwargs):
        effect = await before(*args, **kwargs)
        last[-1].params["amount"] = 2
        return effect

    monkeypatch.setattr(place, "build", capture)
    monkeypatch.setattr(effects, "begin", change)
    assert (await tools.execute_tool(ExecuteInput("a", "t", "r", "call"))).status == "failed"
    assert not seen


@pytest.mark.parametrize(
    ("original", "changed"),
    [(b"x", "x"), ((1,), [1]), ({1: "x"}, {"1": "x"}), ({False, True}, [False, True])],
)
async def test_equal_json_output_does_not_mean_the_same_validated_arguments(
    stores, original, changed
):
    from typing import Any

    seen = []
    value = original

    def convert(_):
        return value

    @tool(approval="Submit?")
    async def place(amount: Annotated[Any, AfterValidator(convert)]) -> str:
        """Submit a typed value."""
        seen.append(amount)
        return "done"

    _, tools = await requested(stores, place, '{"amount":0}')
    assert (await tools.admit_tool(AdmitInput("a", "t", "r", "call"))).decision == "await_human"
    value = changed
    await getattr(tools, "resolve_tool")(request("resolve"))
    assert not seen
