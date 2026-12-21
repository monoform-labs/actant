"""Use the same ordered user prefix for a new request and a legacy recovery."""

from actant.infra.blocks import BLOCKS
from actant.llm.messages import Message
from actant.runtime.temporal.types import RunTurnInput


def messages(payload: RunTurnInput) -> list[Message]:
    return [
        Message(
            role="user",
            content=list(BLOCKS.validate_python(msg.content))
            if isinstance(msg.content, list)
            else msg.content,
            tag=msg.tag,
        )
        for msg in payload.new_messages
    ]


def prefix(stored: list[Message], inbound: list[Message]) -> list[Message]:
    users = [m for m in stored if m.role == "user"]
    if len(users) > len(inbound) or any(
        (m.content, m.tag) != (incoming.content, incoming.tag)
        for m, incoming in zip(users, inbound, strict=False)
    ):
        raise ValueError("stored messages do not match the turn input")
    return users


def unconsumed(payload: RunTurnInput, before_answer: list[Message]) -> int:
    inbound = messages(payload)
    missing = len(inbound) - len(prefix(before_answer, inbound))
    # Only a post-summary batch could have grown on an older workflow.
    if missing and not (payload.compacted or payload.admitted):
        raise ValueError("a recovered answer is missing its input")
    return missing
