"""Runtime store interfaces.

Temporal schedules execution. Thread transactions commit decisions and
delivery obligations together with their application-facing projections.
"""

from __future__ import annotations

from contextlib import AbstractAsyncContextManager
from dataclasses import dataclass, field
from typing import Protocol

from actant.infra.blocks import Block, CompactionBlock
from actant.core import JSONObject
from actant.llm.messages import Message
from actant.runtime.interfaces.receipts import Due, ReceiptStore
from actant.runtime.types.threads import (
    AgentRun,
    AgentThread,
    MessageRecord,
    RunStatus,
)
from actant.infra.sandbox.store import SandboxStore
from actant.tools.calls import ToolCallRecord, ToolCallStatus
from collections.abc import Sequence


class ThreadStore(Protocol):
    async def get_or_create(self, agent_id: str, thread_id: str) -> AgentThread: ...

    async def get(self, agent_id: str, thread_id: str) -> AgentThread: ...

    async def update(self, thread: AgentThread) -> None: ...

    async def list_children(self, thread_id: str) -> list[AgentThread]:
        """Candidate children across agents. Check the parent identity before acting."""
        ...

    async def list_named(self, thread_id: str) -> list[AgentThread]:
        """Every matching agent projection for this thread name."""
        ...

    async def list_for_agent(self, agent_id: str) -> list[AgentThread]: ...


class RunIdReserved(RuntimeError):
    """A competing transaction may still publish this run ID or give it back."""


class RunStore(Protocol):
    async def create(
        self,
        agent_id: str,
        thread_id: str,
        *,
        run_id: str,
        max_turns: int,
    ) -> AgentRun:
        """Return the new run or the unchanged original on replay.

        The minimum initial budget is one turn. A replay keeps the original
        budget even if the requested limit changed.
        A writer that cannot wait for another thread to finish reserving an
        ID raises RunIdReserved. Never expose that thread's uncommitted run.
        """
        ...

    async def get(self, run_id: str) -> AgentRun: ...

    async def latest_id(self, agent_id: str, thread_id: str) -> str | None:
        """The newest retained run ID, including a run that has already closed."""
        ...

    async def update(self, run: AgentRun) -> None: ...

    async def finish(
        self, run_id: str, status: RunStatus, *, stop_reason: str | None = None
    ) -> None: ...

    async def list_for_thread(self, agent_id: str, thread_id: str) -> list[AgentRun]:
        """A thread's runs, newest first: how a product finds what the last run delivered."""
        ...


class MessageStore(Protocol):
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

    async def append_assistant_with_tool_calls(
        self,
        agent_id: str,
        thread_id: str,
        turn_id: str,
        message: Message,
        tool_calls: Sequence[ToolCallRecord],
    ) -> MessageRecord:
        """Atomically persist an agent turn's assistant output and tool calls.

        Writes the assistant message AND its tool-call records in one
        transaction. Either both commit or neither — prevents the state
        where the message claims a tool call that has no corresponding
        ToolCallRecord (which produces a 400 from OpenAI on the next
        turn).
        """
        ...

    async def append_tool_result(
        self,
        agent_id: str,
        thread_id: str,
        turn_id: str,
        tool_call_id: str,
        name: str,
        result: object,
    ) -> MessageRecord:
        """Publish one JSON result per (agent, thread, call), including retries.

        A JSON object is stored as supplied. A scalar or list is stored under
        the key ``value`` as in existing transcripts.
        """
        ...

    async def tool_result_ids(self, agent_id: str, thread_id: str) -> set[str]:
        """Call IDs with a durable result in this transcript, including compacted history."""
        ...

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

    async def context_ids(self, agent_id: str, thread_id: str, *, compact: bool) -> list[str]:
        """The ordered immutable rows used by an ordinary or compacting model request."""
        ...


class ToolCallStore(Protocol):
    async def save(self, tc: ToolCallRecord) -> None: ...

    async def insert_if_absent(self, tc: ToolCallRecord) -> bool:
        """Reserve this call ID without displacing a prior call, in any thread."""
        ...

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


class ThreadProjections(Protocol):
    """The projections that change together at a run boundary."""

    @property
    def threads(self) -> ThreadStore: ...

    @property
    def runs(self) -> RunStore: ...

    @property
    def messages(self) -> MessageStore: ...

    @property
    def tool_calls(self) -> ToolCallStore: ...


@dataclass(frozen=True, slots=True)
class LockedThread:
    agent_id: str
    thread_id: str
    threads: ThreadStore
    runs: RunStore
    messages: MessageStore
    tool_calls: ToolCallStore
    receipts: ReceiptStore
    group: object = field(default_factory=object, repr=False, compare=False)


# Workflow code uses the key without importing a concrete store.
Identity = tuple[str, str]


class RuntimeStores(ThreadProjections, Protocol):
    def thread_transactions(
        self, identities: Sequence[Identity]
    ) -> AbstractAsyncContextManager[dict[Identity, LockedThread]]:
        """Lock related identities in a canonical order and publish their writes together."""
        ...

    async def due_receipts(self, kind: str, scope: str, *, before: float, limit: int) -> list[Due]:
        """Find work to recheck within a thread transaction, oldest due first."""
        ...

    def thread_transaction(
        self, agent_id: str, thread_id: str
    ) -> AbstractAsyncContextManager[LockedThread]:
        """Serialize this thread's writers and commit their projections together.

        The thread exists when the block starts. Use the yielded stores only
        in this task and only inside this block. Never hold the transaction
        across a model, tool or callback. For more than one thread, use
        ``thread_transactions``. Reacquiring a held key, locking out of
        order and nesting SQLite writers can deadlock.
        """
        ...

    @property
    def sandboxes(self) -> SandboxStore:
        """Keyed sandboxes (``actant.infra.sandbox.registry``), recorded beside the projections."""
        ...
