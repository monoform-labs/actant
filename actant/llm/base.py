"""LLM client protocol."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, Literal, Protocol, TypeAlias, get_args

from actant.llm.messages import Message

if TYPE_CHECKING:
    from actant.runtime.events.streaming import StreamListener


#: How a model writes an edit, named as the tool that takes it (:mod:`actant.tools.files`).
EditFormat: TypeAlias = Literal["apply_patch", "edit_files"]

#: How hard a model thinks. A client refuses a level it cannot give when it is made.
ThinkingLevel = Literal["low", "medium", "high", "xhigh", "max"]
THINKING_LEVELS: tuple[ThinkingLevel, ...] = get_args(ThinkingLevel)


class LLMClient(Protocol):
    model_id: str
    #: The format this model edits files best in. Every provider says its own: none is assumed.
    edit_format: EditFormat
    #: What one request may carry, for context compaction (``CompactionConfig``). ``None``:
    #: not known, so never compacted for.
    context_window_tokens: int | None
    max_images_per_request: int | None

    async def complete(
        self,
        system: str,
        messages: Sequence[Message],
        tools: list[dict],
        listener: "StreamListener | None" = None,
        *,
        # Restricts the turn where the API can; elsewhere it changes nothing. The runtime
        # refuses a call outside them either way.
        allowed_tools: tuple[str, ...] = (),
        # Caps this call's output below the provider's default; context
        # compaction sets it so a summary fits the window's remaining margin.
        max_output_tokens: int | None = None,
    ) -> Message:
        """The whole answer; one that did not finish raises ``StreamInterrupted``."""
        ...
