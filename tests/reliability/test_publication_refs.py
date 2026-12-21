"""A successful storage response must identify the bytes handed to the sink."""

from dataclasses import replace

import pytest
from test_publication_race import publishing, saved, check_unknown

from actant.infra.sandbox.base import ArtifactRef
from actant.runtime.temporal.types import ExecuteInput


@pytest.mark.parametrize(
    "kind",
    [
        "name",
        "size",
        "negative",
        "bool",
        "empty",
        "whitespace",
        "nul",
        "line",
        "duplicate",
        "mime",
        "bad_type",
        "timeout",
        "broken",
    ],
)
async def test_no_terminal_result_for_a_missing_or_conflicting_ack(stores, monkeypatch, kind):
    tools, record, _, sandbox, sink, _ = await publishing(stores, monkeypatch)
    sandbox.read.return_value = b"x"

    class Forged:
        def to_dict(self):
            return {"name": "bad", "size": 1, "uri": "mem://wrong", "mime": "text/plain"}

    def reply(*args):
        ref = saved(*args)
        if kind == "timeout":
            raise TimeoutError("private-provider-details")
        if kind == "broken":
            raise RuntimeError("private-provider-details" + chr(0))
        return {
            "name": replace(ref, name="wrong.txt"),
            "size": replace(ref, size=9),
            "negative": replace(ref, size=-2),
            "bool": replace(ref, size=True),
            "empty": replace(ref, uri=""),
            "whitespace": replace(ref, uri=" "),
            "nul": replace(ref, uri="x\0x"),
            "line": replace(ref, uri="x\nx"),
            "duplicate": replace(ref, uri="mem://same"),
            "mime": replace(ref, mime="application/x-wrong"),
            "bad_type": Forged(),
        }[kind]

    sink.save.side_effect = reply
    result = await tools.execute_tool(ExecuteInput("a", "t", "run", record.id))
    assert not result.terminal and result.status == "failed"
    assert sandbox.read.await_count == sink.save.await_count == (2 if kind == "duplicate" else 1)
    await check_unknown(stores, record)
    saved_call = await stores.tool_calls.get(record.id)
    assert "private-provider-details" not in str(saved_call.result)


async def test_only_the_checked_reference_is_published(stores, monkeypatch):
    class Ref(ArtifactRef):
        def to_dict(self) -> dict[str, object]:
            return {"uri": "hidden"}

    tools, record, _, _, sink, _ = await publishing(stores, monkeypatch)

    def save(*args):
        value = saved(*args)
        return Ref(value.name, value.uri, value.mime, value.size)

    sink.save.side_effect = save
    result = await tools.execute_tool(ExecuteInput("a", "t", "run", record.id))
    saved_call = await stores.tool_calls.get(record.id)
    assert result.terminal
    assert saved_call.result["metadata"]["artifacts"] == [
        saved("t", name, b"bytes", "text/plain").to_dict() for name in ("one.txt", "two.txt")
    ]
