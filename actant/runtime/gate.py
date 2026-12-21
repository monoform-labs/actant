"""Host admission at the start of every model turn."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol


@dataclass(frozen=True)
class TurnStart:
    """The turn about to call the model."""

    agent_id: str
    thread_id: str
    run_id: str
    turn_id: str
    turn_index: int


class TurnGate(Protocol):
    """Worker-side check consulted before each model call.

    Return ``None`` to let the turn call the model. Any string, including
    an empty string, holds the input without spending a turn and ends the
    run instead: the model is not called, the run finalizes ``exhausted`` with
    that reason as its ``stop_reason``, and ``RunCompletion`` and
    ``on_complete`` receive it. A refused turn stores its inbound messages
    before it ends. With context compaction the gate can run before that write.

    A check can repeat for the same turn after compaction, an invalidated
    provider response or a lost worker. Implement it as an idempotent check.
    Use actual provider usage for charges. An exception fails the turn and
    with it the run. A non-string reason is a contract error.
    """

    async def __call__(self, turn: TurnStart) -> str | None: ...
