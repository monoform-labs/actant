"""LLM client protocol."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, Literal, Protocol, TypeAlias

from actant.llm.messages import Message

if TYPE_CHECKING:
    from actant.runtime.events.streaming import StreamListener


#: How a model writes an edit, named as the tool that takes it (:mod:`actant.tools.files`).
EditFormat: TypeAlias = Literal["apply_patch", "edit_files"]


class LLMClient(Protocol):
    model_id: str
    #: The format this model edits files best in. Every provider says its own: none is assumed.
    edit_format: EditFormat
    #: Whether ``complete`` can restrict a turn to ``allowed_tools`` natively while
    #: sending the full tool list. ``AgentDefinition.final_tools`` requires it.
    supports_allowed_tools: bool

    async def complete(
        self,
        system: str,
        messages: Sequence[Message],
        tools: list[dict],
        listener: "StreamListener | None" = None,
        *,
        allowed_tools: tuple[str, ...] = (),
        # Caps this call's output below the provider's default; context
        # compaction sets it so a summary fits the window's remaining margin.
        max_output_tokens: int | None = None,
    ) -> Message: ...
