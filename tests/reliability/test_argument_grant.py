"""The call a worker executes must be the one the model actually requested."""

from dataclasses import replace

import pytest
from test_tool_authority import request
from test_workflow_thread import _tool_call
from worker_fixtures import context

from actant import tool
from actant.llm.providers.fake import FakeLLM, FakeResponse
from actant.runtime.temporal.activities import TemporalRuntimeActivities
from actant.runtime.temporal.types import AdmitInput, RunTurnInput, StartRunInput


@pytest.mark.parametrize("stage", ["admit", "execute", "resolve"])
@pytest.mark.parametrize(
    "change", ["action", "type", "turn", "missing", "legacy_changed", "legacy", "valid"]
)
async def test_the_winning_turn_binds_tool_arguments(stores, monkeypatch, stage, change):
    seen = []

    @tool(approval="Proceed?" if stage == "resolve" else None)
    async def place(action: str, flags: dict) -> str:
        """Do one authorized action."""
        seen.append(action)
        return action

    call = replace(
        _tool_call("place", '{"action":"first","flags":{"go":true,"zero":-0.0,"value":1e20}}'),
        id="call",
    )
    model = FakeLLM([FakeResponse(tool_calls=[call])])
    acts = TemporalRuntimeActivities(context(stores, model, [place]))
    await acts.runs.start_run(StartRunInput("a", "t", "r", 3))
    result = await acts.runs.run_turn(RunTurnInput("a", "t", "r", "turn", 1))
    assert len(result.tool_calls) == 1
    if stage != "admit":
        initial = await acts.tools.admit_tool(AdmitInput("a", "t", "r", "call"))
        assert initial.decision == ("await_human" if stage == "resolve" else "execute")

    async with stores.thread_transaction("a", "t") as tx:
        row = await tx.receipts.get("turn", "turn")
        head = await tx.receipts.get("turn_head", "r")
        assert row and head
        if change == "turn":
            await tx.receipts.put(replace(head, data={"turn_id": "later"}, position=2))
        if change.startswith("legacy"):
            data = dict(row.data)
            data.pop("argument_keys", None)
            await tx.receipts.put(replace(row, data=data))
        if change == "missing":
            original = type(tx.receipts).get

            async def omit(self, kind, key):
                if kind == "turn" and key == "turn":
                    return None
                return await original(self, kind, key)

            monkeypatch.setattr(type(tx.receipts), "get", omit)
    if change in ("action", "type", "legacy_changed"):
        load = type(stores.tool_calls).get

        async def changed(self, key):
            record = await load(self, key)
            if change == "type":
                return replace(
                    record, args={**record.args, "flags": {**record.args["flags"], "go": 1}}
                )
            return replace(record, args={**record.args, "action": "changed"})

        monkeypatch.setattr(type(stores.tool_calls), "get", changed)

    outcome = await getattr(acts.tools, stage + "_tool")(request(stage))
    valid = change in ("legacy", "valid")
    if stage == "admit":
        assert outcome.decision == ("execute" if valid else "deny")
    else:
        assert outcome.status == ("completed" if valid else "failed")
    assert seen == (["first"] if valid and stage != "admit" else [])
