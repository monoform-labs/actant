"""Keep historical parallel tool requests structured only beside all their results."""

from dataclasses import replace

import pytest
from test_transcript_order import summary
from test_workflow_thread import _tool_call

from actant.llm.messages import Message
from actant.runtime.compaction import build_view


@pytest.mark.parametrize(
    "shape", ["missing", "one", "gap", "duplicate", "complete", "reversed", "text"]
)
def test_retained_part_of_a_parallel_group_cannot_reopen_a_call(shape):
    first = replace(_tool_call("echo", '{"arg":"one"}'), id="a")
    second = replace(_tool_call("echo", '{"arg":"two"}'), id="b")
    request = Message(
        role="assistant", content="previous", tool_calls=[first, second], tag="task", id="1"
    )
    left = Message(role="tool", tool_call_id="a", content="left", id="2")
    right = Message(role="tool", tool_call_id="b", content="right", id="3")
    text = Message(role="user", content="later", id="4")
    before = {
        "missing": [request],
        "one": [request, left],
        "gap": [request, left, text, right],
        "duplicate": [request, left, replace(right, tool_call_id="a")],
        "complete": [request, left, right],
        "reversed": [request, right, left],
        "text": [replace(request, tool_calls=None), left],
    }[shape]
    marker = Message(role="user", kind="compaction", content=[summary("context", [])], id="5")
    result = build_view([*before, marker])
    assert result.ids == [None, *(m.id for m in before)]
    kept = result.messages[1:]
    if shape in {"complete", "reversed"}:
        assert kept == before
    elif shape == "text":
        assert kept[0] == before[0] and kept[1].role == "user"
    else:
        assert kept[0].role == "assistant" and all(m.role == "user" for m in kept[1:])
        assert all(not m.tool_calls and not m.tool_call_id for m in kept)
        from actant.llm.providers._shared import sanitize_tool_messages

        assert len(sanitize_tool_messages(kept)) == len(kept)
        assert "previous" in str(kept[0].content)
        assert "one" in str(kept[0].content) and "two" in str(kept[0].content)
    assert request.tool_calls == [first, second]
