"""The receiver can deliberately order a carried input before a newer batch."""

from dataclasses import replace

import pytest
from temporalio.exceptions import ApplicationError
from worker_fixtures import context, transcript

from actant.llm.providers.fake import FakeLLM, FakeResponse
from actant.runtime.temporal.activities.runs import RunActivities
from actant.runtime.temporal.types import RunTurnInput, StartRunInput


@pytest.mark.parametrize(
    "ordering", ["swapped", "drop_head", "drop_tail", "empty", "accepted", "legacy_first"]
)
async def test_first_model_request_must_match_all_outstanding_claims_in_order(stores, ordering):
    from test_batch_replay import admit
    from actant.runtime.temporal.types import InboundMessage

    model = FakeLLM([FakeResponse(text="ok")])
    ctx = context(stores, model)
    runs = RunActivities(ctx)
    first, second = await admit(stores, "first"), await admit(stores, "second")
    original = [first, second]
    if ordering == "legacy_first":
        # A carried copy has already established the earlier slot.
        original = [InboundMessage("second", key="second"), first, second]
    started = await runs.start_run(StartRunInput("a", "t", "run", 4, opening=original))
    actual = started.opening if started.opening is not None else original
    payload = RunTurnInput("a", "t", "run", "turn", 1, actual)
    if ordering in {"accepted", "legacy_first"}:
        assert actual == ([first, second] if ordering == "accepted" else [second, first])
        await runs.run_turn(payload)
        assert [m for role, m in await transcript(stores) if role == "user"] == [
            m.content for m in actual
        ]
        return
    offered = {
        "swapped": [second, first],
        "drop_head": [second],
        "drop_tail": [first],
        "empty": [],
    }[ordering]
    with pytest.raises(ApplicationError):
        await runs.run_turn(replace(payload, new_messages=offered))
    assert not model.calls and not await transcript(stores)
    # A bad attempt cannot reserve the wrong view.
    await runs.run_turn(payload)
    assert len(model.calls) == 1


async def test_unordered_claims_from_an_older_worker_still_require_membership(stores):
    from test_batch_replay import admit
    from actant.runtime.temporal.types import InboundMessage

    model = FakeLLM([FakeResponse(text="ok")])
    runs = RunActivities(context(stores, model))
    first, second = await admit(stores, "first"), await admit(stores, "second")
    original = [InboundMessage("second", key="second"), first, second]
    started = await runs.start_run(StartRunInput("a", "t", "run", 4, opening=original))
    assert started.opening == [second, first]
    async with stores.thread_transaction("a", "t") as tx:
        for row in await tx.receipts.ordered("inbox", state="claimed"):
            data = dict(row.data)
            del data["claim_order"]
            await tx.receipts.put(replace(row, data=data))
    payload = RunTurnInput("a", "t", "run", "turn", 1, [second])
    with pytest.raises(ApplicationError):
        await runs.run_turn(payload)
    await runs.run_turn(replace(payload, new_messages=started.opening))
    assert [m for role, m in await transcript(stores) if role == "user"] == ["second", "first"]
