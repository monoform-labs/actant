"""Delegate to subagents and supervise them: ``task`` starts one on a thread of its own and
hands back the thread's id, and the others look at it, instruct it or stop it.

Nothing here waits. A finished subagent messages the thread that started it, which wakes it.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable, Sequence
from dataclasses import asdict, dataclass

from actant.core import JSONObject
from actant.core import JSONValue as JSONValue  # noqa: F401 -- FunctionTool resolves JSONObject here
from actant.tools.base import (
    BaseToolInvocation,
    CallContext,
    SubagentThreads,
    Tool,
    ToolResult,
    ToolSchema,
    make_tool_schema,
)
from actant.tools.function import FunctionTool


@dataclass(frozen=True)
class Subagent:
    """An agent others may delegate to. ``description`` is for the model that chooses."""

    name: str
    description: str
    #: Works in its parent's sandbox, where it can write only in a folder of its own.
    shares_sandbox: bool = False


#: Records a new subagent in the app before it starts, given its name, its thread id and the
#: call that asked. Returns the agent id ``resolve_agent`` will be asked for.
Register = Callable[[str, str, CallContext], Awaitable[str]]


def subagent_tools(subagents: Sequence[Subagent], register: Register | None = None) -> list[Tool]:
    """``task`` and the tools that supervise what it starts. Without ``register``, a
    subagent's name is its agent id."""
    return [
        TaskTool(subagents, register),
        FunctionTool(check_subagent),
        FunctionTool(message_subagent),
        FunctionTool(stop_subagent),
    ]


class TaskTool(Tool):
    name = "task"

    def __init__(self, subagents: Sequence[Subagent], register: Register | None = None) -> None:
        self.subagents = {subagent.name: subagent for subagent in subagents}
        self.register = register
        self.needs_sandbox = any(subagent.shares_sandbox for subagent in subagents)

    @property
    def schema(self) -> ToolSchema:
        choices = "\n".join(f"  - {s.name}: {s.description}" for s in self.subagents.values())
        return make_tool_schema(
            self.name,
            "Start a subagent on a focused task. It works on its own thread while you carry on, "
            f"and messages you when it finishes.\nAvailable subagents:\n{choices}",
            parameters={
                "subagent": {"type": "string", "enum": list(self.subagents)},
                "message": {
                    "type": "string",
                    "description": "All the subagent needs to know: it sees nothing else.",
                },
            },
            required=["subagent", "message"],
        )

    async def build(self, params: JSONObject, ctx: CallContext) -> TaskInvocation:
        """Delegation is one level deep, so a person's approval never travels further."""
        if ctx.parent_thread_id is not None:
            raise ValueError("a subagent cannot start subagents")
        name, message = params.get("subagent"), params.get("message")
        if not isinstance(name, str) or name not in self.subagents:
            raise ValueError(f"unknown subagent {name!r}; valid: {', '.join(self.subagents)}")
        if not isinstance(message, str) or not message.strip():
            raise ValueError("`message` is required")
        return TaskInvocation(params, self.subagents[name], message, self.register, ctx)


class TaskInvocation(BaseToolInvocation[JSONObject, object]):
    def __init__(
        self,
        params: JSONObject,
        subagent: Subagent,
        message: str,
        register: Register | None,
        ctx: CallContext,
    ) -> None:
        super().__init__(params)
        self._subagent = subagent
        self._message = message
        self._register = register
        self._ctx = ctx

    def get_description(self) -> str:
        return f"Delegate to {self._subagent.name}"

    async def execute(self) -> ToolResult:
        threads, name = _threads(self._ctx), self._subagent.name
        thread_id = threads.new_id()
        agent_id = await self._register(name, thread_id, self._ctx) if self._register else name
        await threads.start(
            agent_id, thread_id, self._message, shares_sandbox=self._subagent.shares_sandbox
        )
        # In the output, not the metadata: a viewer finds the subagent's thread by it.
        return ToolResult.ok(
            {
                "subagent": name,
                "thread_id": thread_id,
                "sub_thread_id": thread_id,
                "status": "running",
            }
        )


async def check_subagent(thread_id: str, ctx: CallContext) -> JSONObject:
    """Check how a subagent is going. You are told when it finishes, so do not poll.

    Args:
        thread_id: The id returned when the subagent was started.
    """
    return asdict(await _threads(ctx).check(thread_id))


async def message_subagent(thread_id: str, message: str, ctx: CallContext) -> JSONObject:
    """Send a further instruction to a subagent.

    Args:
        thread_id: The id returned when the subagent was started.
        message: What to tell it.
    """
    await _threads(ctx).send(thread_id, message)
    return {"thread_id": thread_id, "delivered": True}


async def stop_subagent(thread_id: str, ctx: CallContext) -> JSONObject:
    """Stop a subagent whose work is no longer wanted.

    Args:
        thread_id: The id returned when the subagent was started.
    """
    await _threads(ctx).stop(thread_id)
    return {"thread_id": thread_id, "stopped": True}


def _threads(ctx: CallContext) -> SubagentThreads:
    if ctx.subagents is None:
        raise RuntimeError("subagents need a worker run by AgentRuntime")
    return ctx.subagents
