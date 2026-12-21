"""Agent configuration models."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Literal

from actant.llm.base import LLMClient
from actant.llm.messages import Message
from actant.infra.sandbox.access import SandboxAccess
from actant.infra.sandbox.base import SandboxSpec
from actant.tools.registry import OfferObserver, ToolRegistry

if TYPE_CHECKING:
    from actant.runtime.events.streaming import StreamListener
    from actant.tools.base import Tool


@dataclass(frozen=True)
class AgentDefinition:
    id: str
    name: str
    persona: str
    llm: LLMClient
    tools: ToolRegistry
    #: An empty set permits all registered tools. A nonempty set limits both
    #: model schemas and work performed by each tool activity.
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
    #: Tools the last turn of a run is restricted to, with the full tool list still
    #: sent. Each must be registered and allowed, and ``llm`` must support
    #: ``allowed_tools``; a definition that breaks either raises ``ValueError``.
    final_tools: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not self.final_tools:
            return
        unusable = [
            name
            for name in self.final_tools
            if name not in self.tools or (self.tool_allowlist and name not in self.tool_allowlist)
        ]
        if unusable:
            raise ValueError(f"final_tools are not registered and allowed: {unusable}")
        if not self.llm.supports_allowed_tools:
            raise ValueError(f"{type(self.llm).__name__} cannot honour final_tools")

    def allowed_tool(self, name: str) -> Tool | None:
        if self.tool_allowlist and name not in self.tool_allowlist:
            return None
        return self.tools.get(name)

    async def complete(
        self,
        messages: Sequence[Message],
        listener: "StreamListener | None" = None,
        *,
        final_turn: bool = False,
        on_offer: OfferObserver | None = None,
    ) -> Message:
        schemas = self.tools.schemas_for(self.tool_allowlist, on_offer=on_offer)
        if final_turn and self.final_tools:
            answer = await self.llm.complete(
                self.persona,
                [
                    *messages,
                    Message(
                        role="user",
                        content=f"Last turn: use {', '.join(self.final_tools)} to finish your remaining changes.",
                    ),
                ],
                schemas,
                listener,
                allowed_tools=self.final_tools,
            )
            # A client advertising support can still return an unconstrained
            # answer. Never commit a partial tool group from such a response.
            if not answer.tool_calls or any(
                call.function.name not in self.final_tools for call in answer.tool_calls
            ):
                raise ValueError("the final answer must call only final_tools")
            return answer
        return await self.llm.complete(
            self.persona,
            list(messages),
            schemas,
            listener,
        )
