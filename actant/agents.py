"""Agent configuration models."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field, fields
from typing import TYPE_CHECKING, Literal

from actant.llm.base import LLMClient
from actant.llm.messages import Message
from actant.infra.sandbox.access import SandboxAccess
from actant.infra.sandbox.base import SandboxSpec
from actant.settings import AgentSettings
from actant.tools.base import Tool
from actant.tools.registry import ToolRegistry

if TYPE_CHECKING:
    from actant.runtime.events.streaming import StreamListener


@dataclass(frozen=True)
class AgentDefinition(AgentSettings):
    """An agent, and how it runs (``AgentSettings``, whose fields are keyword arguments)."""

    id: str
    name: str
    persona: str
    llm: LLMClient
    tools: ToolRegistry
    tool_allowlist: set[str] = field(default_factory=set)
    max_turns_per_thread: int = 25
    #: Where this agent's sandboxed tools run. ``None`` means no tool may
    #: declare ``needs_sandbox``.
    sandbox: SandboxSpec | None = None
    #: What this agent may write in its sandbox, for an agent that shares one with others.
    #: Tools receive it as ``CallContext.sandbox_access`` and pass it to ``Sandbox.exec``.
    sandbox_access: SandboxAccess | None = None
    #: How a run ends. ``reply``: a turn with no tool calls completes it,
    #: which is right for chat. ``terminal``: only a terminal tool result
    #: (``finish``, or any result with ``metadata["terminal"]``) completes
    #: it; a text-only turn gets one reminder, a second ends the run as
    #: exhausted. Right for task agents, which otherwise end by silence.
    completion: Literal["reply", "terminal"] = "reply"
    #: The only tools the last turn of a run may call, on any model: another call is
    #: answered with a refusal. The full tool list is still sent. Each must be registered
    #: and allowed, or the definition raises ``ValueError``.
    final_tools: tuple[str, ...] = ()
    #: Streamed text, thinking and tool arguments are sent as one event per this many
    #: seconds. The default is one frame of a screen; 0 sends each fragment as it comes.
    stream_interval_s: float = 0.016

    def __post_init__(self) -> None:
        if self.stream_interval_s < 0:
            raise ValueError("stream_interval_s cannot be negative")
        if not self.final_tools:
            return
        unusable = [
            name
            for name in self.final_tools
            if name not in self.tools or (self.tool_allowlist and name not in self.tool_allowlist)
        ]
        if unusable:
            raise ValueError(f"final_tools are not registered and allowed: {unusable}")

    @property
    def settings(self) -> AgentSettings:
        """What the workflow is given: this definition's ``AgentSettings`` fields alone."""
        return AgentSettings(**{f.name: getattr(self, f.name) for f in fields(AgentSettings)})

    def tool(self, name: str) -> Tool | None:
        """The tool this agent may use by that name, whatever the model asks for."""
        if self.tool_allowlist and name not in self.tool_allowlist:
            return None
        return self.tools.get(name)

    async def complete(
        self,
        messages: Sequence[Message],
        listener: "StreamListener | None" = None,
        *,
        only: tuple[str, ...] = (),
    ) -> Message:
        """One model turn; ``only``: the tools it may call, when not all of them."""
        request = list(messages)
        if only:
            note = (
                f"Last turn: call only {', '.join(only)}, to finish your remaining changes. "
                "Any other call is refused."
            )
            request.append(Message(role="user", content=note))
        return await self.llm.complete(
            self.persona,
            request,
            self.tools.schemas_for(self.tool_allowlist),
            listener,
            allowed_tools=only,
        )
