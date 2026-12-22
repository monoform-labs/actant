"""Runtime store interfaces.

The Temporal runtime owns durable execution (inbox, leases, scheduling).
Stores hold projections — threads, runs, messages, and tool calls —
written from inside activities and read by application code.
"""

from __future__ import annotations

from typing import Protocol

from actant.infra.blocks import Block, CompactionBlock
from actant.core import JSONObject
from actant.llm.messages import Message
from actant.runtime.types.threads import (
    AgentRun,
    AgentThread,
    MessageRecord,
    RunStatus,
)
from actant.infra.sandbox.access import SandboxAccess
from actant.infra.sandbox.store import SandboxStore
from actant.tools.calls import ToolCallRecord, ToolCallStatus
from collections.abc import Sequence


class ThreadStore(Protocol):
    async def get_or_create(
        self,
        agent_id: str,
        thread_id: str,
        *,
        task_queue: str | None = None,
        parent_thread_id: str | None = None,
        sandbox_id: str | None = None,
        sandbox_access: SandboxAccess | None = None,
    ) -> AgentThread:
        """The thread, created on first use. ``task_queue`` is kept current; each link given is recorded once: a thread
        keeps the first parent, sandbox and access it was given."""
        ...

    async def unanswered(self, task_queue: str, *, older_than_s: float) -> list[AgentThread]:
        """The queue's threads with no open run and a message queued ``older_than_s`` ago
        that no run has started since: its sender never woke the thread."""
        ...

    async def cancel(self, agent_id: str, thread_id: str) -> str | None:
        """Finish the open run as cancelled and take what is queued into the transcript, so
        it starts nothing. The run's id; ``None``, when none was open. ``KeyError``: no
        such thread."""
        ...

    async def get(self, agent_id: str, thread_id: str) -> AgentThread: ...

    async def update(self, thread: AgentThread) -> None: ...

    async def list_children(self, thread_id: str) -> list[AgentThread]:
        """Direct children across agents; parent thread IDs identify the lineage."""
        ...

    async def list_for_agent(self, agent_id: str) -> list[AgentThread]: ...


class RunClosedError(RuntimeError):
    """The run ended (a cancel, most often) before this write, which was not made."""


class RunStore(Protocol):
    """A thread's runs. Each write holds the thread's row, so a run's end and its last turn
    never interleave: whichever is first decides."""

    async def create(
        self,
        agent_id: str,
        thread_id: str,
        *,
        run_id: str,
        max_turns: int,
    ) -> AgentRun:
        """Open the thread's run; if ``run_id`` exists already, that run, unchanged."""
        ...

    async def create_for_queued(
        self, agent_id: str, thread_id: str, *, run_id: str, max_turns: int
    ) -> AgentRun | None:
        """``create``, when a message is queued for the run to answer; else ``None``."""
        ...

    async def get(self, run_id: str) -> AgentRun: ...

    async def save_turn(
        self,
        run_id: str,
        turn_id: str,
        answer: Message,
        tool_calls: Sequence[ToolCallRecord],
        *,
        reminder: str | None = None,
    ) -> bool:
        """Store a turn whole: the answer, its tool calls, the turn counts, and the user
        message ``reminder`` after them. False, storing nothing, when the turn is stored
        already; ``RunClosedError`` when the run has ended."""
        ...

    async def finish(
        self, run_id: str, status: RunStatus, *, stop_reason: str | None = None
    ) -> AgentRun | None:
        """End a run, with a result for each of its tool calls that has none. The run as it
        ended: the first end stands. ``None``: no such run."""
        ...

    async def list_for_thread(self, agent_id: str, thread_id: str) -> list[AgentRun]:
        """A thread's runs, newest first: how a product finds what the last run delivered."""
        ...


class MessageStore(Protocol):
    async def enqueue(
        self,
        agent_id: str,
        thread_id: str,
        content: str | list[Block],
        *,
        tag: str | None = None,
        key: str | None = None,
        wake_cancelled: bool = True,
    ) -> bool:
        """Store a message for the thread's next turn to take; queued messages are in no
        transcript read. A ``key`` the thread already has stores nothing. False when the
        thread was cancelled and not ``wake_cancelled``: the message is in the transcript,
        and nothing should run for it."""
        ...

    async def queued(self, agent_id: str, thread_id: str) -> list[Message]:
        """The messages no turn has taken, in the order they were sent."""
        ...

    async def take(self, messages: Sequence[Message], *, run_id: str, turn_id: str) -> None:
        """Put queued messages at the transcript's end, in this order. One already taken
        keeps its place. ``RunClosedError`` when the run has ended."""
        ...

    async def append_user(
        self,
        agent_id: str,
        thread_id: str,
        content: str | list[Block],
        *,
        tag: str | None = None,
        turn_id: str | None = None,
    ) -> MessageRecord:
        """``turn_id``: the turn this message was stored by (its inbound messages, a
        reminder), so a turn attempted again finds what it already stored."""
        ...

    async def append_compaction(
        self, agent_id: str, thread_id: str, block: CompactionBlock
    ) -> MessageRecord:
        """Append a compaction row: ``kind="compaction"``, content ``[block]``."""
        ...

    async def append_assistant(
        self, agent_id: str, thread_id: str, turn_id: str, message: Message
    ) -> MessageRecord: ...

    async def append_tool_result(
        self,
        agent_id: str,
        thread_id: str,
        turn_id: str,
        tool_call_id: str,
        name: str,
        result: object,
    ) -> MessageRecord: ...

    async def list_for_thread(self, agent_id: str, thread_id: str) -> list[Message]:
        """The full transcript, compaction rows included: for viewing and replay."""
        ...

    async def list_for_turn(self, agent_id: str, thread_id: str, turn_id: str) -> list[Message]:
        """The messages stored with ``turn_id``, in transcript order: what a turn
        attempted again after its worker was lost already stored."""
        ...

    async def list_for_model(self, agent_id: str, thread_id: str) -> list[Message]:
        """What the model's view is built from: the latest compaction row and every
        row after it, plus the rows it keeps, in transcript order. A thread that never
        compacted returns every row."""
        ...


class ToolCallStore(Protocol):
    async def save(self, tc: ToolCallRecord) -> None: ...

    async def update_status(
        self,
        tc_id: str,
        status: ToolCallStatus,
        *,
        result: object = None,
        prompt: str | None = None,
        wait_request: JSONObject | None = None,
    ) -> bool:
        """Atomically update a nonterminal call; terminal outcomes are immutable."""
        ...

    async def finish_waiting(
        self,
        tc_id: str,
        status: ToolCallStatus,
        *,
        result: object,
    ) -> bool:
        """Atomically finish a WAITING call; return whether this caller won."""
        ...

    async def get(self, tc_id: str) -> ToolCallRecord: ...

    async def get_group(self, group_id: str) -> list[ToolCallRecord]: ...

    async def get_by_run(self, run_id: str) -> list[ToolCallRecord]: ...

    async def get_open_for_thread(self, agent_id: str, thread_id: str) -> list[ToolCallRecord]: ...


class RuntimeStores(Protocol):
    @property
    def threads(self) -> ThreadStore: ...

    @property
    def runs(self) -> RunStore: ...

    @property
    def messages(self) -> MessageStore: ...

    @property
    def tool_calls(self) -> ToolCallStore: ...

    @property
    def sandboxes(self) -> SandboxStore:
        """Keyed sandboxes (``actant.infra.sandbox.registry``), recorded beside the projections."""
        ...
