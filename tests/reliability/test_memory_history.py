"""History consumers need the turn identity without a reference to a mutable row."""

import pytest

from actant.llm.messages import Message
from actant.runtime.stores import InMemoryRuntimeStores
from actant.runtime.stores.in_memory import InMemoryMessageStore


async def test_history_keeps_the_saved_turn_and_message_ids_inside_their_scope():
    stores = InMemoryRuntimeStores()
    read = stores.messages.list_with_turns
    await stores.messages.append_user("a", "t", "question")
    await stores.messages.append_user("b", "t", "other", turn_id="foreign")
    async with stores.thread_transaction("a", "t") as tx:
        saved = await tx.messages.append_assistant(
            "a", "t", "turn", Message(role="assistant", content="answer")
        )
        [(first, turn)] = await read("a", "t")
        assert first.content == "question" and turn is None
        messages = tx.messages
        assert isinstance(messages, InMemoryMessageStore)
        staged = await messages.list_with_turns("a", "t")
        assert staged[-1][1] == "turn"
    with pytest.raises(RuntimeError, match="transaction"):
        await messages.list_with_turns("a", "t")
    rows = await read("a", "t")
    assert [(row.content, turn) for row, turn in rows] == [("question", None), ("answer", "turn")]
    rows[-1][0].content = "changed"
    answer, which = (await read("a", "t"))[-1]
    assert (answer.id, answer.content, which) == (saved.id, "answer", "turn")
