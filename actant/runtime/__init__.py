"""Public Temporal runtime, thread handles, and execution contracts."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from actant.runtime.temporal.activities.context import AgentResolver
    from actant.runtime.completion import RunCompletion, RunCompletionHandler
    from actant.runtime.gate import TurnGate, TurnStart
    from actant.runtime.temporal.types import (
        ActivityTimeouts,
        CompactionConfig,
        TemporalRuntimeConfig,
    )
    from actant.runtime.thread import ThreadHandle
    from actant.runtime.local import LocalRun, LocalThreadRuntime
from actant.runtime.runtime import AgentRuntime
from actant.runtime.drains import thread_drained
from actant.runtime.delegation import require_invocation
from actant.runtime.checkpoints import current_run_id, read_checkpoint, write_checkpoint
from actant.runtime.notes import (
    Note,
    admitted_note,
    pending_notes,
    post_note,
    read_note,
    record_notes,
)
from actant.runtime.admission import (
    accepted_message,
    MessageAlreadyAccepted,
    MessageConflict,
    MessageReceipt,
    SubmissionState,
)
from actant.runtime.dispatch import DeliveryPending
from actant.runtime.stops import CancellationHandler, CancellationReceipt, CancellationState
from actant.runtime.snapshot import ThreadSnapshot, thread_snapshot
from actant.runtime.views import ThreadView, thread_views
from actant.runtime.effects import EffectState, ToolEffect
from actant.runtime.name_cleanup import NameCleanup, pending_name_cleanups
from actant.runtime.reconciliation import (
    reconcile_name_cleanup,
    reconcile_application_sandbox_absence,
    reconcile_sandbox_absence,
    reconcile_tool_effect,
    tool_effect,
)

__all__ = [
    "LocalRun",
    "LocalThreadRuntime",
    "AgentRuntime",
    "thread_drained",
    "require_invocation",
    "current_run_id",
    "read_checkpoint",
    "write_checkpoint",
    "Note",
    "admitted_note",
    "pending_notes",
    "post_note",
    "read_note",
    "record_notes",
    "CancellationReceipt",
    "CancellationHandler",
    "CancellationState",
    "ThreadSnapshot",
    "thread_snapshot",
    "ThreadView",
    "thread_views",
    "EffectState",
    "ToolEffect",
    "reconcile_tool_effect",
    "reconcile_application_sandbox_absence",
    "reconcile_sandbox_absence",
    "NameCleanup",
    "pending_name_cleanups",
    "reconcile_name_cleanup",
    "tool_effect",
    "DeliveryPending",
    "accepted_message",
    "MessageAlreadyAccepted",
    "MessageConflict",
    "MessageReceipt",
    "SubmissionState",
    "AgentResolver",
    "ActivityTimeouts",
    "CompactionConfig",
    "RunCompletion",
    "RunCompletionHandler",
    "TemporalRuntimeConfig",
    "ThreadHandle",
    "TurnGate",
    "TurnStart",
]


def __getattr__(name: str) -> Any:
    if name == "AgentResolver":
        from actant.runtime.temporal.activities.context import AgentResolver

        return AgentResolver
    if name in {"LocalRun", "LocalThreadRuntime"}:
        from actant.runtime import local

        return getattr(local, name)
    if name == "AgentRuntime":
        from actant.runtime.runtime import AgentRuntime

        return AgentRuntime
    if name in {"RunCompletion", "RunCompletionHandler"}:
        from actant.runtime import completion

        return getattr(completion, name)
    if name in {"TurnGate", "TurnStart"}:
        from actant.runtime import gate

        return getattr(gate, name)
    if name in {"ActivityTimeouts", "CompactionConfig", "TemporalRuntimeConfig"}:
        from actant.runtime.temporal import types

        return getattr(types, name)
    if name == "ThreadHandle":
        from actant.runtime.thread import ThreadHandle

        return ThreadHandle
    raise AttributeError(f"module 'actant.runtime' has no attribute {name!r}")
