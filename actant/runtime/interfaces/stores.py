"""Runtime store interfaces.

The rows are the truth: what was said, what ran, and what is still owed. Temporal is
told of them by signals that carry no facts, and does the work.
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
    StoredTurn,
    ThreadActivity,
    ThreadLinks,
)
from actant.infra.sandbox.store import SandboxStore
from actant.tools.calls import ToolCallRecord, ToolCallStatus
from collections.abc import Sequence


class ThreadStore(Protocol):
    async def get_or_create(
        self, agent_id: str, thread_id: str, links: ThreadLinks | None = None
    ) -> AgentThread:
        """The thread with ``links`` recorded, as ``MessageStore.enqueue`` does."""
        ...

    async def unattended(self, task_queue: str, *, older_than_s: float) -> list[AgentThread]:
        """Find unread messages and unsettled runs at least that old on this queue.
        Also include answers no workflow has taken, regardless of age."""
        ...

    async def cancel(
        self, agent_id: str, thread_id: str, *, run_id: str | None = None
    ) -> str | None:
        """Cancel the named run or the whole thread including queued messages.
        Return the cancelled run the workflow may still be on. Raise KeyError for a missing thread."""
        ...

    async def get(self, agent_id: str, thread_id: str) -> AgentThread: ...

    async def activity(self, keys: Sequence[tuple[str, str]]) -> list[ThreadActivity]:
        """Existing (agent, thread) pairs in input order, with each queue and run read together."""
        ...

    async def list_children(self, thread_id: str, run_id: str | None = None) -> list[AgentThread]:
        """The thread's direct children, across agents; with ``run_id``, those that run
        last sent work to."""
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
        """Open the thread's run, for every message now queued; one still open is ended as
        abandoned. If ``run_id`` exists already, that run, unchanged."""
        ...

    async def wanted(self, agent_id: str, thread_id: str, run_id: str) -> bool:
        """Whether ``create_for_queued`` has a message to open this run for, or opened it."""
        ...

    async def create_for_queued(
        self, agent_id: str, thread_id: str, *, run_id: str, max_turns: int
    ) -> AgentRun | None:
        """``create``, when a message is queued that no run was opened for; else ``None``."""
        ...

    async def get(self, run_id: str) -> AgentRun: ...

    async def save_turn(
        self,
        run_id: str,
        turn_id: str,
        answer: Message,
        tool_calls: Sequence[ToolCallRecord],
        *,
        reminder: Message | None = None,
    ) -> StoredTurn | None:
        """Store a turn whole: the answer, its tool calls, the turn counts, and the
        message ``reminder`` after them. ``None``, storing nothing, when the turn is stored
        already; ``RunClosedError`` when the run has ended."""
        ...

    async def finish(
        self, run_id: str, status: RunStatus, *, stop_reason: str | None = None
    ) -> AgentRun | None:
        """End a run, with a result for each of its tool calls that has none. The run as it
        ended: the first end stands. ``None``: no such run."""
        ...

    async def unsettled(self, agent_id: str, thread_id: str) -> list[AgentRun]:
        """The thread's runs that have not been settled, oldest first."""
        ...

    async def settle(self, run_id: str) -> None:
        """Nothing more is owed for this ended run: its parent knows, its cancel is cleaned
        up."""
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
        links: ThreadLinks | None = None,
    ) -> bool:
        """Store a message for the thread's next turn to take; queued messages are in no
        transcript read. Repeating a ``key`` stores nothing and raises ``MessageConflict``
        if the content or tag differs. False when the
        thread was cancelled and not ``wake_cancelled``: the message is in the transcript,
        and nothing should run for it. ``links`` are recorded with it, or
        ``RunClosedError`` when their ``parent_run_id`` has ended."""
        ...

    async def queued(self, agent_id: str, thread_id: str) -> list[Message]:
        """The messages no turn has taken, in the order they were sent."""
        ...

    async def inbox(self, agent_id: str, thread_id: str) -> list[Message]:
        """Tagged user messages in transcript order, followed by all queued messages."""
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

    async def tagged(self, run_id: str, tag: str) -> bool:
        """Whether the run stored a message with this tag."""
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

    async def latest_tagged(
        self, agent_id: str, thread_id: str, through: str, tags: Sequence[str]
    ) -> list[Message]:
        """The last message per tag through the boundary, in transcript order."""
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

    async def get(self, tc_id: str) -> ToolCallRecord: ...

    async def answer(self, tc_id: str, resolution: JSONObject) -> None:
        """Store a person's answer to a waiting call; the first stands."""
        ...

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
