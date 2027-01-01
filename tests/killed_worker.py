"""One worker process of ``test_worker_killed``: ``python killed_worker.py`` with its setup
in the environment. Its model and tools depend only on what is stored, so any worker can go
on with another's thread."""

from __future__ import annotations

import asyncio
import os
import random
from collections.abc import Sequence
from pathlib import Path

from temporalio.client import Client

from actant import AgentDefinition, tool
from actant.llm.base import EditFormat
from actant.llm.messages import Message, ToolCall, ToolCallFunction
from actant.runtime import AgentRuntime, TemporalRuntimeConfig
from actant.runtime.events.streaming import StreamListener
from actant.settings import ActivityTimeouts
from actant.tools import ToolRegistry
from actant.tools.base import current_call
from runtime_fixtures import open_schema, static_agents

AGENT = "a"
#: Calls in one turn, and turns that make them: half of a turn's calls may run twice.
CALLS, TURNS = 12, 3


class Model:
    """Asks for a group of calls each turn, then ends."""

    model_id = "scripted"
    edit_format: EditFormat = "edit_files"
    context_window_tokens: int | None = None
    max_images_per_request: int | None = None

    async def complete(
        self,
        system: str,
        messages: Sequence[Message],
        tools: list[dict],
        listener: StreamListener | None = None,
        *,
        allowed_tools: tuple[str, ...] = (),
        max_output_tokens: int | None = None,
    ) -> Message:
        asked = [m for m in messages if m.tool_calls]
        answered = [m for m in messages if m.role == "tool"]
        if len(answered) != CALLS * len(asked):
            raise AssertionError(f"asked before its group ended: {len(answered)} answers")
        if len(asked) == TURNS:
            return Message(role="assistant", content="done")
        names = ["once", "again"] * (CALLS // 2)
        calls = [
            ToolCall(
                id=f"{len(asked)}-{i}",
                function=ToolCallFunction(name=name, arguments=f'{{"n": "{len(asked)}-{i}"}}'),
            )
            for i, name in enumerate(names)
        ]
        return Message(role="assistant", tool_calls=calls)


async def _write(name: str, n: str) -> str:
    log = Path(os.environ["LOG"])
    with log.open("a") as file:
        call = current_call()
        assert call is not None
        file.write(f"{name} {call.thread_id} {n} {os.getpid()}\n")
    await asyncio.sleep(random.uniform(0.1, 0.8))
    return f"{name} {n}"


@tool
async def once(n: str) -> str:
    """Write a line that may be written only once."""
    return await _write("once", n)


@tool(retry_safe=True)
async def again(n: str) -> str:
    """Write a line that may be written again."""
    return await _write("again", n)


async def main() -> None:
    agent = AgentDefinition(
        id=AGENT,
        name="a",
        persona="p",
        llm=Model(),
        tools=ToolRegistry([once, again]),
        activity_timeouts=ActivityTimeouts(tool_s=30, tool_heartbeat_s=3, turn_heartbeat_s=3),
    )
    async with open_schema(os.environ["SCHEMA"]) as stores:
        client = await Client.connect(os.environ["TEMPORAL"])
        runtime = AgentRuntime(
            client=client,
            stores=stores,
            config=TemporalRuntimeConfig(task_queue=os.environ["QUEUE"]),
            resolve_agent=static_agents({AGENT: agent}),
        )
        await runtime.run_worker()


if __name__ == "__main__":
    asyncio.run(main())
