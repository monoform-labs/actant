"""Agent thread lifecycle models.

The rows say what is so and what is owed; Temporal only does the work they name.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum

from actant.infra.sandbox.access import SandboxAccess
from actant.llm.messages import Message
from actant.tools.calls import ToolCallRecord

#: Why a run ended when a later execution or run found it open.
ABANDONED = "the workflow running it ended first"


class ThreadStatus(StrEnum):
    IDLE = "idle"
    ACTIVE = "active"
    FAILED = "failed"
    CANCELLED = "cancelled"


class RunStatus(StrEnum):
    """Run lifecycle.

    ``ACTIVE`` while a turn is in flight, ``IDLE`` after a normal
    completion, terminal otherwise.
    """

    ACTIVE = "active"
    IDLE = "idle"
    EXHAUSTED = "exhausted"
    FAILED = "failed"
    CANCELLED = "cancelled"


class RunOutcome(StrEnum):
    """How a run ended."""

    COMPLETED = "completed"
    EXHAUSTED = "exhausted"
    FAILED = "failed"
    CANCELLED = "cancelled"


@dataclass
class AgentThread:
    id: str
    agent_id: str
    status: ThreadStatus = ThreadStatus.IDLE
    turn_count: int = 0
    active_run_id: str | None = None
    #: The queue of the workers that run it: where its last message was sent through.
    task_queue: str | None = None
    parent_thread_id: str | None = None
    parent_turn_id: str | None = None
    parent_tool_call_id: str | None = None
    #: The id of a sandbox the thread works in but does not own (opened by a product
    #: through ``SandboxRegistry.open``): its tools attach to it and never close it.
    #: ``None``: the thread's own sandbox, under the thread's id, opened on first use.
    sandbox_id: str | None = None
    #: What this thread may write in its sandbox, set by whoever started it; ``None``: the
    #: agent definition's ``sandbox_access``.
    sandbox_access: SandboxAccess | None = None


@dataclass(frozen=True)
class ThreadLinks:
    """What a thread is tied to, recorded with the message that opens it; the first of each
    stands, but for ``task_queue`` and the parent's run and call, which are the last
    message's."""

    task_queue: str | None = None
    parent_thread_id: str | None = None
    #: The parent's run this is sent for. Nothing is stored once that run has ended.
    parent_run_id: str | None = None
    #: The parent's tool call that started it, whose thread is told when a run of it ends.
    parent_tool_call_id: str | None = None
    sandbox_id: str | None = None
    sandbox_access: SandboxAccess | None = None


@dataclass(frozen=True)
class StoredTurn:
    """A turn as its rows have it: a call whose id was taken has another."""

    answer: Message
    tool_calls: list[ToolCallRecord]


@dataclass
class AgentRun:
    id: str
    agent_id: str
    thread_id: str
    status: RunStatus = RunStatus.ACTIVE
    turn_count: int = 0
    max_turns: int = 25
    #: Why a run ended when the status alone does not say (an exhausted task
    #: agent that stopped without finishing, for one).
    stop_reason: str | None = None


@dataclass(frozen=True)
class ThreadActivity:
    """Latest run, tagged user messages in transcript order, then all queued messages."""

    actor: AgentThread
    run: AgentRun | None
    messages: list[Message]
    waiting: bool


@dataclass(frozen=True)
class MessageRecord:
    id: str
    agent_id: str
    thread_id: str
    message: object
