"""A partial legacy answer still belongs to a particular run and slot."""

from dataclasses import replace

import pytest
from temporalio.exceptions import ApplicationError
from worker_fixtures import context

from actant.llm.messages import Message
from actant.llm.providers.fake import FakeLLM, FakeResponse
from actant.runtime.interfaces.receipts import Receipt
from actant.runtime.temporal.activities.runs import RunActivities
from actant.runtime.temporal.types import RunTurnInput, StartRunInput


@pytest.mark.parametrize(
    "case",
    [
        "earlier_run",
        "shifted",
        "increased",
        "negative",
        "reuse",
        "gap",
        "wrong_head",
        "control",
        "prior",
    ],
)
async def test_legacy_charge_requires_consistent_retained_evidence(stores, case):
    model = FakeLLM([FakeResponse(text="one")])
    runs = RunActivities(context(stores, model))
    thread = await stores.threads.get_or_create("a", "t")
    await stores.threads.update(replace(thread, turn_count=5))
    await runs.start_run(StartRunInput("a", "t", "r", 4))
    if case in {"reuse", "gap", "prior"}:
        await runs.run_turn(RunTurnInput("a", "t", "r", "first", 6, run_turn_index=1))

    index = {"earlier_run": 5, "gap": 8, "prior": 7}.get(case, 6)
    ordinal = {"shifted": 2, "gap": 3, "prior": 2}.get(case, 1)
    run = await stores.runs.get("r")
    if case == "increased":
        await stores.runs.update(replace(run, max_turns=8))
    if case == "negative":
        await stores.runs.update(replace(run, turn_count=-1))
    thread = await stores.threads.get("a", "t")
    await stores.threads.update(replace(thread, turn_count=index))
    await stores.messages.append_assistant(
        "a", "t", "legacy", Message(role="assistant", content="already answered")
    )
    async with stores.thread_transaction("a", "t") as tx:
        if case == "wrong_head":
            await tx.receipts.put(Receipt("turn_head", "r", {"turn_id": "other"}, position=index))
        before = await tx.receipts.get("budget", "r")
    original = await stores.runs.get("r")
    retry = RunTurnInput("a", "t", "r", "legacy", index, run_turn_index=ordinal)
    if case in {"control", "prior"}:
        answer = await runs.run_turn(retry)
        assert answer == await runs.run_turn(retry) and not answer.stop_reason
        assert (await stores.runs.get("r")).turn_count == ordinal
    else:
        with pytest.raises(ApplicationError):
            await runs.run_turn(retry)
        assert await stores.runs.get("r") == original
        async with stores.thread_transaction("a", "t") as tx:
            assert await tx.receipts.get("budget", "r") == before
            assert await tx.receipts.get("turn", "legacy") is None
    assert len(model.calls) == int(case in {"reuse", "gap", "prior"})
