"""How an agent runs, apart from its model and tools: plain values a workflow can carry."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal


@dataclass(frozen=True)
class ActivityTimeouts:
    """How long one model turn, one compaction, and one tool call may run, in seconds.

    Each is the activity's ``start_to_close_timeout``: a tool that opens a sandbox
    needs at least the sandbox's own open budget here. A run completion handler has
    ``tool_s`` too. A tool call (its admission and what follows a run, too) that stops
    heartbeating for ``tool_heartbeat_s`` is treated as lost (its worker died), and a
    model turn or a compaction for ``turn_heartbeat_s``; set each longer than the activity's own beat,
    every ``actant.infra.temporal.HEARTBEAT_EVERY_S``.
    """

    turn_s: float = 600.0
    compact_s: float = 600.0
    tool_s: float = 600.0
    tool_heartbeat_s: float = 120.0
    turn_heartbeat_s: float = 120.0

    def __post_init__(self) -> None:
        limits = (self.turn_s, self.compact_s, self.tool_s)
        if min(*limits, self.tool_heartbeat_s, self.turn_heartbeat_s) <= 0:
            raise ValueError("activity timeouts must be positive")


@dataclass(frozen=True)
class CompactionConfig:
    """When to compact the model's context, and what survives it verbatim.

    Compaction is one summarizing call on the agent's own model, with no tools,
    made when the next request would pass ``threshold`` of the context window
    or carry more images than allowed. It never truncates, rewrites or deletes
    a stored message. The model then sees the system prompt, the summary, the
    latest message of each tag in ``keep`` (in transcript order), and the
    messages from the boundary on. Tool results are tagged ``tool:<name>``;
    an app tags what it sends (``send_message(..., tag="brief")``)::

        CompactionConfig(threshold=0.9, keep=["brief", "tool:read_checklist"])

    With ``background``, the summary is written ahead of need: once a request
    passes that fraction of the window (or of the image limit), a summary of
    everything before the open turn starts beside the turns, which keep
    running on the full context. It is swapped in at the next turn boundary
    after it is ready, with every message stored since kept after it. It is
    written in a workflow of its own, so a run that ends never waits on it. A
    turn waits on a summary only when it would cross ``threshold`` itself::

        CompactionConfig(threshold=0.9, background=0.5, keep=["tool:checklist"])

    ``summarizer`` names a model client the worker registers
    (``AgentRuntime(summarizers={"fast": client})``) to write the summary on
    instead of the agent's own model: a smaller model, configured with little or
    no reasoning, makes the call faster. A request that client cannot take (past
    its declared window or image limit) is summarized on the agent's model.
    ``summary_tokens`` caps the summary's output (the default is 16,000, less
    when the window's margin is smaller); output tokens are most of the call's
    time. A summary that runs into the cap was cut short, so it is written again
    on the agent's own model with the default cap: a summary is never truncated::

        CompactionConfig(summarizer="fast", summary_tokens=4_000)

    ``prompt`` replaces actant's generic summary instruction (``COMPACTION_PROMPT``)
    for an app that knows what its agents must carry across a compaction; the
    runtime's ``compaction_instructions`` and the length line ``summary_tokens``
    adds still follow it. ``None`` keeps the generic one::

        CompactionConfig(prompt="<compaction_request>...</compaction_request>")

    ``images=False`` sends the summary call no images, each as its
    ``[image id=...]`` label alone: the summary is text, and on a context
    heavy with pictures they are much of the call's input and time. The image
    index is then written from what the conversation said about each one::

        CompactionConfig(images=False)

    ``image_limit="drop_oldest"`` stops the image limit from triggering a summary:
    a request past it is sent with its oldest images replaced by their
    ``[image id=...]`` label (``recall_image`` shows one again), in chunks of
    half the limit so the cached prefix stays stable. Only the context window
    then summarizes, and no text is lost. ``"summarize"`` (the default)
    summarizes at either limit::

        CompactionConfig(image_limit="drop_oldest")

    The limits are the model client's: its ``context_window_tokens`` and
    ``max_images_per_request``; one it does not know (``None``) is not checked.
    ``max_images`` lowers the image limit, for either ``image_limit``: fewer
    pictures cost less and hold the model's attention better::

        CompactionConfig(image_limit="drop_oldest", max_images=120)

    Unrelated to ``history_size_threshold``, which rotates Temporal's event history.
    """

    threshold: float = 0.9
    keep: list[str] = field(default_factory=list)
    background: float | None = None
    summarizer: str | None = None
    summary_tokens: int | None = None
    prompt: str | None = None
    images: bool = True
    image_limit: Literal["summarize", "drop_oldest"] = "summarize"
    max_images: int | None = None

    def __post_init__(self) -> None:
        if self.background is not None and not 0 < self.background < self.threshold:
            raise ValueError("background must be above 0 and below threshold")
        if self.summary_tokens is not None and self.summary_tokens < 256:
            raise ValueError("summary_tokens must be at least 256")
        if self.max_images is not None and self.max_images < 1:
            raise ValueError("max_images must be at least 1")
        if self.prompt is not None and not self.prompt.strip():
            raise ValueError("prompt must not be empty; None keeps the generic one")


@dataclass(frozen=True, kw_only=True)
class AgentSettings:
    """The part of an ``AgentDefinition`` its thread's workflow needs. The worker that
    resolves the agent reads it as each run opens, and the run keeps it to its end."""

    #: Hand a message sent to a running thread to the model on the run's next turn,
    #: after the last turn's tool results, rather than at the next run.
    interleave_inbox: bool = False
    #: Summarize the model's context near its real limits. ``None`` never compacts.
    context_compaction: CompactionConfig | None = None
    #: How long a model turn, a compaction and a tool call may each run.
    activity_timeouts: ActivityTimeouts = field(default_factory=ActivityTimeouts)
    #: How long a call may wait for a person's answer. No worker is held meanwhile.
    external_resolution_timeout_seconds: int = 7 * 24 * 60 * 60
