"""Prepare the same view for a model call and the summary that may replace it."""

from __future__ import annotations

import logging
from dataclasses import replace

from actant.agents import AgentDefinition
from actant.infra.assets import AssetContext
from actant.llm.assets import prepare_messages
from actant.llm.base import LLMClient
from actant.llm.messages import Message
from actant.runtime.compaction import (
    ModelView,
    count_images,
    crossed_limits,
    drop_oldest_images,
    measure_request,
    pending_start,
)
import actant.runtime.temporal.activities.summary_jobs as summary_jobs
from actant.runtime.temporal.activities.context import ActivityContext
from actant.runtime.temporal.types import (
    CompactionConfig,
    CompactionTrigger,
)

logger = logging.getLogger("actant.runtime.temporal.activities.runs")


async def prepare(
    context: ActivityContext,
    messages: list[Message],
    agent_id: str,
    thread_id: str,
    run_id: str,
    turn_id: str,
    *,
    max_images: int | None = None,
) -> list[Message]:
    """The app's preprocessor, the oldest images past ``max_images`` dropped from
    view, then assets resolved for one model call."""
    if context.message_preprocessor is not None:
        messages = await context.message_preprocessor(messages)
    if max_images is not None:
        messages = drop_oldest_images(messages, max_images)
    return await prepare_messages(
        messages,
        context.assets,
        AssetContext(agent_id, thread_id, run_id, turn_id),
    )


def client_limit(llm: LLMClient, name: str) -> int | None:
    value = getattr(llm, name, None)
    return value if isinstance(value, int) and not isinstance(value, bool) and value > 0 else None


def _limits(agent: AgentDefinition) -> tuple[int | None, int | None]:
    return (
        client_limit(agent.llm, "context_window_tokens"),
        client_limit(agent.llm, "max_images_per_request"),
    )


def image_cap(agent: AgentDefinition, config: CompactionConfig | None) -> int | None:
    """The image limit a request is held under by dropping its oldest images, when the
    setting says so and the model declares one."""
    if config is None or config.image_limit != "drop_oldest":
        return None
    return client_limit(agent.llm, "max_images_per_request")


def compaction_trigger(
    agent: AgentDefinition,
    fraction: float,
    model_view: ModelView,
    request: list[Message],
    prepared: list[Message],
    *,
    ahead: bool = False,
    dropping: bool = False,
) -> CompactionTrigger | None:
    """Measure the request and fix the summary boundary before another writer can append."""
    window, max_images = _limits(agent)
    if dropping:
        max_images = None  # held under by dropping the oldest, never summarized for
    if window is None and max_images is None:
        return None
    measure = measure_request(agent.persona, request, usage_from=model_view.usage_from)
    measure = replace(measure, images=count_images(prepared))
    reason = crossed_limits(
        measure,
        context_window_tokens=window,
        max_images_per_request=max_images,
        threshold=fraction,
        image_threshold=fraction if ahead else 1.0,
    )
    if reason is None:
        return None
    floor = 1 if model_view.compaction is not None else 0
    start = pending_start(model_view.messages, floor=floor)
    if ahead:
        through = model_view.ids[start - 1] if start > floor else None
        if through is None:
            return None
        return CompactionTrigger(
            reason=reason,
            tokens=measure.tokens,
            images=measure.images,
            through=through,
            source_revision=summary_jobs.source_revision(model_view, start),
        )
    if start <= floor:
        # Nothing stored before the pending messages but the last summary: a new
        # one could replace nothing, and dropping content is not allowed.
        logger.warning(
            "actant.compaction.nothing_to_summarize agent=%s reason=%s tokens=%s images=%s",
            agent.id,
            reason,
            measure.tokens,
            measure.images,
        )
        return None
    carried = [i for i in model_view.ids[start:] if i is not None]
    return CompactionTrigger(
        reason=reason,
        tokens=measure.tokens,
        images=measure.images,
        carried=carried,
        through=model_view.ids[start - 1],
        source_revision=summary_jobs.source_revision(model_view, start),
    )
