"""Tool registry."""

from __future__ import annotations

from collections.abc import Callable, Sequence

from actant.tools.base import Tool, ToolSchema

OfferObserver = Callable[[Tool, ToolSchema], None]


class ToolRegistry:
    def __init__(self, tools: Sequence[Tool] | None = None) -> None:
        self._tools: dict[str, Tool] = {}
        for tool in tools or []:
            self.register(tool)

    def register(self, tool: Tool) -> None:
        if tool.name in self._tools:
            raise ValueError(f"Tool {tool.name!r} is already registered")
        self._tools[tool.name] = tool

    def get(self, name: str) -> Tool | None:
        return self._tools.get(name)

    def names_for(self, allowlist: set[str] | None = None) -> tuple[str, ...]:
        """Snapshot the offered names in schema order before waiting for the model."""
        return tuple(name for name in self._tools if not allowlist or name in allowlist)

    def schemas_for(
        self,
        allowlist: set[str] | None = None,
        *,
        on_offer: OfferObserver | None = None,
    ) -> list[ToolSchema]:
        """Observe the schema actually being sent, before the provider can mutate it."""
        schemas = []
        for name in self.names_for(allowlist):
            tool = self._tools[name]
            schema = tool.schema
            if on_offer is not None:
                on_offer(tool, schema)
            schemas.append(schema)
        return schemas

    def __contains__(self, name: str) -> bool:
        return name in self._tools
