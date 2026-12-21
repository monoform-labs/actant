"""A legacy answer can cover only the inputs visible before its assistant row."""

from dataclasses import replace
from unittest.mock import AsyncMock

import pytest
from temporalio.exceptions import ApplicationError
from test_batch_replay import admit
from worker_fixtures import context

from actant.llm.messages import Message
from actant.llm.providers.fake import FakeLLM
from actant.runtime import admission
from actant.runtime.temporal.activities.runs import FINISH_REMINDER, RunActivities
from actant.runtime.temporal.types import RunTurnInput, StartRunInput


@pytest.mark.parametrize("case", ["text", "tag", "order", "omitted", "short", "suffix", "exact"])
async def test_recover_a_matching_prefix_and_return_only_a_proven_suffix(stores, case):
    first, second = await admit(stores, "first"), await admit(stores, "second")
    model = FakeLLM([])
    ctx = context(stores, model)
    ctx.resolve_agent = AsyncMock(
        return_value=replace(await ctx.agent("a", "t"), completion="terminal")
    )
    runs = RunActivities(ctx)
    await runs.start_run(StartRunInput("a", "t", "r", 4, opening=[first, second]))
    thread = await stores.threads.get("a", "t")
    await stores.threads.update(replace(thread, turn_count=1))
    await stores.messages.append_user(
        "a",
        "t",
        "wrong" if case == "text" else "first",
        tag="changed" if case == "tag" else first.tag,
        turn_id="answer",
    )
    if case not in {"short", "suffix", "omitted"}:
        await stores.messages.append_user("a", "t", "second", tag=second.tag, turn_id="answer")
    await stores.messages.append_assistant(
        "a", "t", "answer", Message(role="assistant", content="done")
    )
    await stores.messages.append_user("a", "t", FINISH_REMINDER, turn_id="answer")
    offered = (
        [second, first] if case == "order" else [first] if case == "omitted" else [first, second]
    )
    payload = RunTurnInput(
        "a", "t", "r", "answer", 1, offered, compacted=case == "suffix", run_turn_index=1
    )
    valid = case in {"exact", "suffix"}
    if valid:
        result = await runs.run_turn(payload)
        assert result.unconsumed == int(case == "suffix") and result.reminded
        assert result == await runs.run_turn(payload)
    else:
        with pytest.raises(ApplicationError):
            await runs.run_turn(payload)
    assert not model.calls and (await stores.runs.get("r")).turn_count == int(valid)
    async with stores.thread_transaction("a", "t") as tx:
        for message in (first, second):
            row = await tx.receipts.get("inbox", message.request_id)
            receipt = admission.decode(tx, row).receipt
            covered = valid and (message == first or case == "exact")
            assert receipt.turn_id == ("answer" if covered else None)
            assert (row.state == "accepted") == (case == "suffix" and message == second)
