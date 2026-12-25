"""Serializable payloads crossing Temporal workflow/activity boundaries.

All types here cross the workflow/activity boundary, so they are frozen
dataclasses with JSON-friendly fields (primitives, dicts, lists, nested
dataclasses) and no live runtime objects (stores, hooks, agents).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any

from actant.runtime.types.threads import RunOutcome
from actant.settings import ActivityTimeouts, AgentSettings, CompactionConfig


# === Configuration ===


@dataclass(frozen=True)
class TemporalRuntimeConfig:
    """Connection and lifecycle configuration for Actant's Temporal runtime. How an agent
    runs is its own (``AgentDefinition``)."""

    address: str = "localhost:7233"
    namespace: str = "default"
    task_queue: str = "actant-runtime"
    workflow_id_prefix: str = "actant-thread"
    # Allow active activities to finish before worker shutdown requests cancellation.
    graceful_shutdown_timeout_seconds: float = 0.0
    # Activities (model turns, tool calls) one worker runs at once. None keeps
    # the Temporal SDK's default of 100, which no single process should size by.
    max_concurrent_activities: int | None = None
    # Soft threshold for triggering continue_as_new at the run boundary.
    # Replay walks every event so very long histories slow workflow tasks
    # down. 5_000 is a starting point; tune via load test.
    history_size_threshold: int = 5_000
    # How often a worker looks for its queue's threads that are owed something and have no
    # workflow (a message never woke them, or their workflow was ended from outside), and
    # how long it has to have been owed.
    attend_every_s: float = 60.0

    def __post_init__(self) -> None:
        if self.attend_every_s <= 0:
            raise ValueError("attend_every_s must be positive")


# === Names ===
#
# Stable identifiers for the Temporal APIs that still require names.


class ActivityName(StrEnum):
    """Activity names registered on the worker.

    Workflows dispatch through typed method references. Explicit registered
    names keep the Temporal wire contract stable if Python symbols move.
    """

    START_RUN = "start_run"
    RUN_TURN = "run_turn"
    COMPACT_CONTEXT = "compact_context"
    SUMMARIZE_CONTEXT = "summarize_context"
    STORE_SUMMARY = "store_summary"
    ADMIT_TOOL = "admit_tool"
    EXECUTE_TOOL = "execute_tool"
    RESOLVE_TOOL = "resolve_tool"
    FINALIZE_TOOL_GROUP = "finalize_tool_group"
    FINALIZE_RUN = "finalize_run"
    NOTIFY_RUN_COMPLETED = "notify_run_completed"
    OPEN_THREAD = "open_thread"
    SETTLE_RUN = "settle_run"
    APPLY_THREAD_CANCELLATION = "apply_thread_cancellation"


class SignalName(StrEnum):
    """Workflow signal names. Used by ``signal_with_start`` and
    ``handle.signal``. The strings match the ``@workflow.signal``
    method names on ``AgentThreadWorkflow``.

    Deferred tool resolutions arrive as durable signals. Temporal records
    them even when the workflow has not reached its wait condition yet.
    """

    WAKE = "wake"
    CANCEL = "cancel"
    RESOLVE_TOOL = "resolve_tool"


# === Outcomes ===


class AdmitDecision(StrEnum):
    """Output of ``admit_tool``: who produces this call's result.

    ``EXECUTE`` → workflow fires ``execute_tool``; the tool produces it.
    ``DENY`` → terminal; admission already persisted the refusal as the
    result, so the workflow does nothing.
    ``AWAIT_HUMAN`` → workflow suspends until a person answers.

    Only ``AWAIT_HUMAN`` suspends. That is the whole of what the workflow
    needs to know from this; which of the other two produced the result is
    the activity's business.
    """

    EXECUTE = "execute"
    DENY = "deny"
    AWAIT_HUMAN = "await_human"


class ExecuteStatus(StrEnum):
    """Output of ``execute_tool`` and ``resolve_tool``."""

    COMPLETED = "completed"
    FAILED = "failed"


# === Workflow input ===


@dataclass(frozen=True)
class ThreadInput:
    agent_id: str
    thread_id: str
    history_size_threshold: int = 5_000
    #: JSON its starter gives each of this run's tool calls (``CallContext.context``): what a
    #: tool would otherwise query its starter's workflow for, which a busy workflow refuses
    #: once its query buffer is full. Kept across ``continue_as_new``.
    context: dict[str, Any] = field(default_factory=dict)


# === Activity I/O ===


@dataclass(frozen=True)
class StartRunInput:
    agent_id: str
    thread_id: str
    run_id: str


@dataclass(frozen=True)
class StartedRun:
    """A run and what its agent gives it, or the ``error`` that lets it take no turn."""

    turn_count: int = 0
    max_turns: int = 1
    settings: AgentSettings = field(default_factory=AgentSettings)
    error: str | None = None


@dataclass(frozen=True)
class FinalizeRunInput:
    agent_id: str
    thread_id: str
    run_id: str
    outcome: RunOutcome
    turn_count: int
    stop_reason: str | None = None


@dataclass(frozen=True)
class OpenedThread:
    """What earlier executions of a thread's workflow left owed, and its agent's settings."""

    unsettled: list[FinalizeRunInput] = field(default_factory=list)
    settings: AgentSettings = field(default_factory=AgentSettings)


@dataclass(frozen=True)
class FinalizedRun:
    outcome: RunOutcome  # as the run's row has it: a cancel may have come first
    notify: bool  # a completion handler is still to be told, by ``notify_run_completed``


@dataclass(frozen=True)
class RunTurnInput:
    agent_id: str
    thread_id: str
    run_id: str
    turn_id: str
    turn_index: int
    # Take the thread's queued messages before the model call: a run's first turn, and
    # every turn of an agent with ``interleave_inbox``.
    take_queued: bool = False
    # The run's compaction limits; ``None`` never measures the request.
    context_compaction: CompactionConfig | None = None
    # Set when the workflow calls this turn again after compacting for it:
    # the turn gate already admitted it, and it must not ask to compact twice.
    compacted: bool = False
    # A background summary that is ready: stored as the compaction row before
    # anything else this turn does (``ContextSummary``).
    summary: ContextSummary | None = None
    # The turn gate already admitted this turn (it is run again after waiting
    # on a background summary); it is measured again.
    admitted: bool = False


@dataclass(frozen=True)
class CompactionTrigger:
    """``run_turn``'s measurement of a request that would cross a limit.

    ``tokens`` is the last turn's reported usage plus an estimate of what was
    added since; ``images`` is exact. ``carried`` names the stored messages (by id) of
    the turn still open (an assistant tool call and its results), which the
    summary does not replace and the compaction keeps whole.
    """

    reason: str
    tokens: int
    images: int
    carried: list[str] = field(default_factory=list)
    # A background trigger's boundary: the last stored message the summary
    # replaces. Later messages are all kept when it is stored.
    through: str | None = None
    # The compaction the request was built on: a later one has already done this.
    base: str | None = None


@dataclass(frozen=True)
class CompactContextInput:
    agent_id: str
    thread_id: str
    run_id: str
    turn_id: str
    turn_index: int
    trigger: CompactionTrigger
    config: CompactionConfig = field(default_factory=CompactionConfig)


@dataclass(frozen=True)
class ContextSummary:
    """A background summary, written but not yet stored.

    ``base`` is the compaction row the summarized view started from; a summary
    whose base is no longer the latest is stale and dropped unstored.
    """

    summary: str
    through: str
    base: str | None
    trigger: CompactionTrigger


@dataclass(frozen=True)
class SummaryJob:
    """A background summary's own workflow (``ContextSummaryWorkflow``): what to
    summarize, and how long the summary call may take."""

    compact: CompactContextInput
    timeouts: ActivityTimeouts


@dataclass(frozen=True)
class StoreSummaryInput:
    agent_id: str
    thread_id: str
    run_id: str
    summary: ContextSummary
    config: CompactionConfig = field(default_factory=CompactionConfig)


@dataclass(frozen=True)
class ToolCallSpec:
    """Subset of ``ToolCallRecord`` that the workflow needs to fan out tools.

    Activities reload the full ``ToolCallRecord`` from the store via ``id``.
    Keeping the workflow payload small bounds the per-event history size.
    """

    id: str
    group_id: str
    run_id: str
    turn_id: str
    turn_index: int
    name: str


@dataclass(frozen=True)
class TurnResult:
    turn_id: str
    turn_index: int
    tool_calls: list[ToolCallSpec] = field(default_factory=list)
    # The run goes on though the turn asked for no tools.
    goes_on: bool = False
    # Why the run ends as exhausted: a task agent stopped without finishing, or the
    # worker's turn gate refused the turn.
    stop_reason: str | None = None
    # The request this turn would send crosses a compaction limit. Nothing
    # was sent: the workflow compacts, then runs the turn again.
    compaction: CompactionTrigger | None = None
    # The request passed ``CompactionConfig.background``: the turn ran, and the
    # workflow starts a summary beside the next turns if none is running.
    summarize: CompactionTrigger | None = None


@dataclass(frozen=True)
class AdmitInput:
    agent_id: str
    thread_id: str
    run_id: str
    tool_call_id: str


@dataclass(frozen=True)
class AdmitOutcome:
    """Whether a call may run. What the tool's own check raises refuses it, as ``reason``."""

    tool_call_id: str
    decision: AdmitDecision
    reason: str | None = None
    # With ``AWAIT_HUMAN``: what the person is asked.
    wait_request: dict[str, Any] | None = None


@dataclass(frozen=True)
class ExecuteInput:
    agent_id: str
    thread_id: str
    run_id: str
    tool_call_id: str
    #: The thread's ``ThreadInput.context``.
    context: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ExecuteOutcome:
    """How a call ended. What the tool raises is a ``FAILED`` call, its error the result."""

    tool_call_id: str
    status: ExecuteStatus
    terminal: bool = False


@dataclass(frozen=True)
class ResolveToolInput:
    """Apply the answer on the call's row; with none there, the wait expired."""

    agent_id: str
    thread_id: str
    run_id: str
    tool_call_id: str


@dataclass(frozen=True)
class ThreadRef:
    agent_id: str
    thread_id: str


# === Query views ===


@dataclass(frozen=True)
class ThreadStateView:
    agent_id: str
    thread_id: str
    #: The messages no turn has taken.
    inbox_size: int
    turn_count_total: int
    current_run_id: str | None
    cancelled: bool
