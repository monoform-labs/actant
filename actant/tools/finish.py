"""The explicit end of a task run.

A chat agent is done when it answers. A task agent has to say so: ``finish``
ends the run (its result is terminal) and names the deliverables, files in
the thread's sandbox that the runtime stores as artifacts and reports on the
run's completion. Agents without a sandbox can still call it with no paths.
"""

from __future__ import annotations

from actant.core import JSONObject
from actant.tools.base import (
    BaseDeclarativeTool,
    BaseToolInvocation,
    CallContext,
    ToolInvocation,
    ToolResult,
    make_tool_schema,
)

DESCRIPTION = (
    "Call once, when the work is complete. `summary` is your final answer; `paths` are "
    "files in your workspace to hand back as deliverables. This ends the run."
)


def deliverable_paths(raw: object) -> list[str]:
    """Validate all paths before publishing. The sink receives only the basename."""
    if not isinstance(raw, list):
        raise ValueError("deliverables must be a list of workspace paths")
    names: set[str] = set()
    paths: list[str] = []
    for path in raw:
        if not isinstance(path, str) or "\0" in path or path.startswith("/"):
            raise ValueError("each deliverable must be a relative workspace path")
        parts = path.split("/")
        name = parts[-1]
        if not name.strip() or name == "." or ".." in parts:
            raise ValueError("each deliverable must name a workspace file")
        if name in names:
            raise ValueError("deliverables need distinct filenames even in separate directories")
        names.add(name)
        paths.append(path)
    return paths


class _FinishInvocation(BaseToolInvocation[JSONObject, JSONObject]):
    def get_description(self) -> str:
        return "Finishing"

    async def execute(self) -> ToolResult:
        if not isinstance(self.params.get("summary"), str) or self.params.keys() - {
            "summary",
            "paths",
        }:
            return ToolResult.fail("finish expects a summary string and optional paths")
        try:
            paths = deliverable_paths(self.params.get("paths", []))
        except ValueError as error:
            return ToolResult.fail(str(error))
        return ToolResult.ok(
            {"status": "done", "summary": self.params["summary"]},
            terminal=True,
            deliverables=paths,
        )


class FinishTool(BaseDeclarativeTool):
    def __init__(self, description: str = DESCRIPTION) -> None:
        super().__init__(
            "finish",
            make_tool_schema(
                "finish",
                description,
                parameters={
                    "summary": {"type": "string", "description": "The final answer, briefly."},
                    "paths": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "Relative workspace paths with distinct filenames.",
                    },
                },
                required=["summary"],
            ),
        )

    async def build(self, params: JSONObject, ctx: CallContext) -> ToolInvocation:
        del ctx
        return _FinishInvocation(params)
