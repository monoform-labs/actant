"""The subagents of one thread: started, supervised and reported on through the runtime."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from typing import Protocol
from uuid import uuid4

from actant.infra.blocks import TextBlock
from actant.infra.sandbox.access import SandboxAccess
from actant.infra.sandbox.base import Sandbox
from actant.llm.messages import Message
from actant.runtime.completion import RunCompletion
from actant.runtime.interfaces.stores import RuntimeStores
from actant.runtime.types.threads import AgentThread, RunOutcome
from actant.tools.base import SubagentState
from actant.tools.calls import ToolCallRecord

#: What the tag of a subagent's report starts with; its run id follows.
REPORT_TAG = "subagent_run:"


class Threads(Protocol):
    """The part of ``AgentRuntime`` that starts, wakes and stops threads."""

    @property
    def stores(self) -> RuntimeStores: ...

    async def send_message(
        self,
        agent_id: str,
        thread_id: str,
        content: str,
        *,
        parent_thread_id: str | None = None,
        parent_run_id: str | None = None,
        parent_tool_call_id: str | None = None,
        tag: str | None = None,
        key: str | None = None,
        sandbox_id: str | None = None,
        sandbox_access: SandboxAccess | None = None,
        wake_cancelled: bool = True,
    ) -> str: ...

    async def cancel_thread(self, agent_id: str, thread_id: str) -> None: ...

    async def cancel_children(self, thread_id: str, run_id: str) -> None: ...


@dataclass(frozen=True)
class SharedSandbox:
    """A subagent's place in its parent's sandbox: reads all of it, writes in ``folder``."""

    #: The sandbox's id: its owner's thread id, unless the app opened it under another.
    sandbox_id: str
    thread_id: str
    folder: str

    @property
    def access(self) -> SandboxAccess:
        return SandboxAccess(SandboxAccess.user_for(self.thread_id), (self.folder,))

    @property
    def note(self) -> str:
        return (
            "You work in the sandbox of the agent that asked. You can read all of it "
            f"and write only in {self.folder}."
        )


@dataclass(frozen=True)
class SubagentReport:
    """What a parent is told when a run of its subagent ends."""

    subagent: str
    thread_id: str
    status: RunOutcome
    reason: str | None
    summary: str
    files: list[str]


@dataclass(frozen=True)
class ThreadSubagents:
    """``CallContext.subagents``: what one tool call may do with its own thread's subagents."""

    runtime: Threads
    call: ToolCallRecord
    parent: AgentThread
    sandbox: Sandbox | None

    def new_id(self) -> str:
        return uuid4().hex[:12]

    async def start(
        self, agent_id: str, thread_id: str, message: str, *, shares_sandbox: bool
    ) -> None:
        if not shares_sandbox:
            return await self._open(agent_id, thread_id, message)
        shared = await self._share_sandbox(thread_id)
        await self._open(agent_id, thread_id, f"{message}\n\n{shared.note}", shared)

    async def _open(
        self, agent_id: str, thread_id: str, message: str, shared: SharedSandbox | None = None
    ) -> None:
        """Send the first message, once however often the call runs."""
        await self.runtime.send_message(
            agent_id,
            thread_id,
            message,
            parent_thread_id=self.parent.id,
            parent_run_id=self.call.run_id,
            parent_tool_call_id=self.call.id,
            key=f"task:{self.call.id}",
            sandbox_id=shared.sandbox_id if shared else None,
            sandbox_access=shared.access if shared else None,
        )

    async def _share_sandbox(self, thread_id: str) -> SharedSandbox:
        """Make the subagent's folder, which its own user has no right to make."""
        if self.sandbox is None:
            raise RuntimeError("a subagent can share a sandbox only if its parent has one")
        folder = f"agents/{thread_id}"
        made = await self.sandbox.exec(["mkdir", "-p", folder], timeout=60)
        if made.returncode:
            raise RuntimeError(f"could not make {folder}: {made.stderr}")
        return SharedSandbox(self.parent.sandbox_id or self.parent.id, thread_id, folder)

    async def check(self, thread_id: str) -> SubagentState:
        child = await self._child(thread_id)
        return SubagentState(
            thread_id=thread_id,
            status=child.status.value,
            turn_count=child.turn_count,
            latest=await _last_said(self.runtime.stores, child.agent_id, thread_id),
        )

    async def send(self, thread_id: str, message: str) -> None:
        child = await self._child(thread_id)
        await self.runtime.send_message(
            child.agent_id,
            thread_id,
            message,
            parent_thread_id=self.parent.id,
            parent_run_id=self.call.run_id,
            key=f"supervise:{self.call.id}",
        )

    async def stop(self, thread_id: str) -> None:
        child = await self._child(thread_id)
        await self.runtime.cancel_thread(child.agent_id, thread_id)

    async def _child(self, thread_id: str) -> AgentThread:
        for child in await self.runtime.stores.threads.list_children(self.parent.id):
            if child.id == thread_id:
                return child
        raise ValueError(f"no subagent of yours has the thread {thread_id!r}")


async def report(runtime: Threads, completion: RunCompletion, child: AgentThread) -> None:
    """Tell the thread whose tool call started ``child`` that its run ended, once per run.
    Whoever stopped a subagent already knows."""
    if child.parent_tool_call_id is None or completion.outcome is RunOutcome.CANCELLED:
        return
    asked = await runtime.stores.tool_calls.get(child.parent_tool_call_id)
    ended = SubagentReport(
        subagent=str(asked.args.get("subagent", child.agent_id)),
        thread_id=child.id,
        status=completion.outcome,
        reason=completion.stop_reason,
        summary=await _last_said(runtime.stores, child.agent_id, child.id),
        files=[str(file["name"]) for file in completion.artifacts],
    )
    tag = REPORT_TAG + completion.run_id
    await runtime.send_message(
        asked.agent_id,
        asked.thread_id,
        f"Subagent finished:\n```json\n{json.dumps(asdict(ended), indent=2)}\n```",
        tag=tag,
        key=tag,
        wake_cancelled=False,
    )


async def _last_said(stores: RuntimeStores, agent_id: str, thread_id: str) -> str:
    history = await stores.messages.list_for_thread(agent_id, thread_id)
    said = (_text(m) for m in reversed(history) if m.role == "assistant")
    return next((text for text in said if text.strip()), "")


def _text(message: Message) -> str:
    if isinstance(message.content, list):
        return "\n".join(b.text for b in message.content if isinstance(b, TextBlock))
    return message.content or ""
