"""Activities that summarize a thread's context, and when a turn's request needs it."""

from __future__ import annotations

import logging
import time
from dataclasses import replace

from temporalio import activity
from temporalio.exceptions import ApplicationError

from actant.agents import AgentDefinition
from actant.infra.blocks import CompactionBlock
from actant.infra.temporal import heartbeating
from actant.llm.base import LLMClient
from actant.llm.errors import StreamInterrupted
from actant.llm.messages import Message
from actant.runtime.compaction import (
    SUMMARY_MAX_OUTPUT_TOKENS,
    ModelView,
    build_view,
    compaction_request,
    count_images,
    crossed_limits,
    measure_request,
    pending_start,
)
from actant.runtime.temporal.activities.context import ActivityContext
from actant.runtime.temporal.types import (
    ActivityName,
    CompactContextInput,
    CompactionTrigger,
    ContextSummary,
    StoreSummaryInput,
)
from actant.settings import CompactionConfig

logger = logging.getLogger(__name__)


class CompactionActivities:
    """Write a summary of what a thread's model has seen, and store it as a row."""

    def __init__(self, context: ActivityContext) -> None:
        self.context = context

    @activity.defn(name=ActivityName.COMPACT_CONTEXT)
    async def compact_context(self, payload: CompactContextInput) -> None:
        """Summarize the model's view before the carried turn, on the agent's own model
        with no tools, and append the compaction row. No stored message changes.

        The summary call carries at most what the last request carried, so it is
        under the image limit, and its output is capped to the window's margin. If
        the call fails the activity fails, retryable, and the thread keeps its full
        context. One already compacted since, by an attempt whose worker was lost, is done.
        """
        rows = await self.context.stores.messages.list_for_model(
            payload.agent_id, payload.thread_id
        )
        if _latest_compaction(rows) != payload.trigger.base:
            return
        await self.store(
            payload.agent_id,
            payload.thread_id,
            payload.run_id,
            await self._summarize(payload),
            payload.config.keep,
            turn_id=payload.turn_id,
            turn_index=payload.turn_index,
        )

    @activity.defn(name=ActivityName.SUMMARIZE_CONTEXT)
    async def summarize_context(self, payload: CompactContextInput) -> ContextSummary:
        """Write a summary of everything through the trigger's boundary, beside the
        turns, and store nothing: the workflow stores it at a turn boundary."""
        return await self._summarize(payload)

    @activity.defn(name=ActivityName.STORE_SUMMARY)
    async def store_summary(self, payload: StoreSummaryInput) -> None:
        """Store a ready background summary while no run is open."""
        await self.store(
            payload.agent_id,
            payload.thread_id,
            payload.run_id,
            payload.summary,
            payload.config.keep,
        )

    async def _summarize(self, payload: CompactContextInput) -> ContextSummary:
        """One call with no tools, on the configured summarizer or the agent's own model,
        summarizing the view through the trigger's boundary (``through``, else before
        ``carried``)."""
        async with heartbeating():
            return await self._write(payload)

    async def _write(self, payload: CompactContextInput) -> ContextSummary:
        config = payload.config
        agent = await self.context.agent(payload.agent_id, payload.thread_id)
        view = build_view(
            await self.context.stores.messages.list_for_model(payload.agent_id, payload.thread_id)
        )
        cut = _cut(view, payload.trigger)
        through = view.ids[cut - 1]
        if through is None:
            raise ApplicationError("nothing to summarize", non_retryable=True)
        summarized = view.messages[:cut]
        request = await self._request(payload, agent, summarized, config.summary_tokens)
        tokens = measure_request(agent.persona, request, usage_from=view.usage_from).tokens
        llm = self._summarizer(agent, config, tokens, count_images(request))
        summary = None
        if llm is not agent.llm or config.summary_tokens is not None:
            summary = await self._quick_summary(payload, agent, llm, request, tokens)
            if summary is None:  # written again, whole
                request = await self._request(payload, agent, summarized, None)
        if summary is None:
            summary = await self._summary_call(agent, agent.llm, request, tokens, None)
        if not summary:
            raise ApplicationError("the summary call returned no summary", non_retryable=True)
        return ContextSummary(
            summary=summary, through=through, base=view.compaction_id, trigger=payload.trigger
        )

    async def _request(
        self,
        payload: CompactContextInput,
        agent: AgentDefinition,
        summarized: list[Message],
        cap: int | None,
    ) -> list[Message]:
        """The summary call's messages; with a ``cap``, asked to fit it."""
        config = payload.config
        instructions = self.context.compaction_instructions
        if cap is not None:
            # Half the cap in words: on a context dense with ids and numbers a word is
            # about a token, and a summary asked for 3/4 of the cap in words reached 98% of
            # it (3,910 of 4,000), close to being cut short and written again whole.
            length = (
                f"Fit the summary in about {cap // 2} words: lists over prose, every open "
                "item and key fact kept, nothing narrated."
            )
            instructions = f"{instructions}\n\n{length}" if instructions else length
        return await self.context.prepare(
            compaction_request(summarized, instructions, config.prompt, images=config.images),
            payload.agent_id,
            payload.thread_id,
            payload.run_id,
            payload.turn_id,
            max_images=image_cap(agent, config),
        )

    async def _quick_summary(
        self,
        payload: CompactContextInput,
        agent: AgentDefinition,
        llm: LLMClient,
        request: list[Message],
        tokens: int,
    ) -> str | None:
        """A summary on ``llm`` within the configured cap, or ``None`` when it failed or was
        cut short: the caller writes it again on the agent's own model with the default cap."""
        cap = payload.config.summary_tokens
        reason = "it ran into the cap"
        try:
            summary = await self._summary_call(agent, llm, request, tokens, cap)
        except ApplicationError as error:
            # A provider may refuse an answer that reaches the cap rather than return it.
            summary, reason = None, str(error)
        if summary is None:
            logger.warning(
                "actant.compaction.summary_retried agent=%s thread=%s model=%s cap=%s why=%s",
                agent.id,
                payload.thread_id,
                llm.model_id,
                cap,
                reason,
            )
        return summary

    def _summarizer(
        self, agent: AgentDefinition, config: CompactionConfig, tokens: int, images: int
    ) -> LLMClient:
        """The client the summary is written on: the configured summarizer when it can take
        the request (its declared window and image limit), else the agent's own model."""

        if config.summarizer is None:
            return agent.llm
        llm = self.context.summarizers.get(config.summarizer)
        if llm is None:
            raise ApplicationError(
                f"no summarizer named {config.summarizer!r} is registered",
                non_retryable=True,
            )
        window, max_images = llm.context_window_tokens, llm.max_images_per_request
        output = config.summary_tokens or SUMMARY_MAX_OUTPUT_TOKENS
        if (window is not None and tokens + output > window) or (
            max_images is not None and images > max_images
        ):
            logger.info(
                "actant.compaction.summarizer_too_small agent=%s model=%s tokens=%s images=%s",
                agent.id,
                llm.model_id,
                tokens,
                images,
            )
            return agent.llm
        return llm

    async def _summary_call(
        self,
        agent: AgentDefinition,
        llm: LLMClient,
        request: list[Message],
        tokens: int,
        cap: int | None,
    ) -> str | None:
        """The summary, or ``None`` when it used its whole ``cap`` (cut short)."""

        window = llm.context_window_tokens
        max_output = min(cap or SUMMARY_MAX_OUTPUT_TOKENS, SUMMARY_MAX_OUTPUT_TOKENS)
        if window is not None:
            max_output = min(max_output, window - tokens)
            if max_output < 1:
                raise ApplicationError(
                    f"no room in the {window}-token window for a summary of {tokens} tokens",
                    non_retryable=True,
                )
        started = time.perf_counter()
        try:
            response = await llm.complete(
                agent.persona, request, [], None, max_output_tokens=max_output
            )
        except Exception as exc:
            # Never fall back to dropping context. Retryable: the workflow backs off and
            # tries again within the run; when every attempt fails, the run fails and says why.
            # A refusal, or a summary out of length, would only end the same way again.
            final = isinstance(exc, StreamInterrupted) and not exc.retryable
            raise ApplicationError(f"the summary call failed: {exc}", non_retryable=final) from exc
        logger.info(
            "actant.compaction.summary agent=%s model=%s seconds=%.1f input=%s output=%s",
            agent.id,
            llm.model_id,
            time.perf_counter() - started,
            response.input_tokens,
            response.output_tokens,
        )
        if cap is not None and (response.output_tokens or 0) >= max_output:
            return None
        return response.content.strip() if isinstance(response.content, str) else ""

    async def store(
        self,
        agent_id: str,
        thread_id: str,
        run_id: str,
        summary: ContextSummary,
        keep: list[str],
        *,
        turn_id: str | None = None,
        turn_index: int | None = None,
    ) -> None:
        """Append the compaction row for ``summary``. It replaces the messages through
        its boundary; every message the model sees after the boundary is kept, with
        the latest one of each ``keep`` tag before it. Nothing is stored when the context was
        compacted since the summary started."""
        rows = await self.context.stores.messages.list_for_model(agent_id, thread_id)
        latest = _latest_compaction(rows)
        if latest != summary.base:
            logger.info(
                "actant.compaction.stale agent=%s thread=%s base=%s latest=%s",
                agent_id,
                thread_id,
                summary.base,
                latest,
            )
            return
        # A tag may reach behind an earlier summary. The suffix is already in the view.
        kept = await self.context.stores.messages.latest_tagged(
            agent_id, thread_id, summary.through, keep
        )
        after = [m.id for m in rows].index(summary.through) + 1
        kept.extend(m for m in rows[after:] if m.kind == "message")
        trigger = summary.trigger
        block = CompactionBlock(
            summary=summary.summary,
            kept=[m.id for m in kept if m.id is not None],
            seen=rows[-1].id,
            reason=trigger.reason,
            tokens_before=trigger.tokens,
            images_before=trigger.images,
            tokens_after=0,
            images_after=0,
        )
        row = Message(role="user", content=[block], kind="compaction")
        fresh = build_view([*kept, row])
        prepared = await self.context.prepare(
            fresh.messages, agent_id, thread_id, run_id, turn_id or ""
        )
        agent = await self.context.agent(agent_id, thread_id)
        after = measure_request(agent.persona, fresh.messages, usage_from=fresh.usage_from)
        block = block.model_copy(
            update={"tokens_after": after.tokens, "images_after": count_images(prepared)}
        )
        record = await self.context.stores.messages.append_compaction(agent_id, thread_id, block)
        thread = await self.context.stores.threads.get_or_create(agent_id, thread_id)
        events = self.context.events(thread, run_id=run_id, turn_id=turn_id, turn_index=turn_index)
        await events.on_context_compacted(record.id, block)


def _latest_compaction(rows: list[Message]) -> str | None:
    return next((m.id for m in reversed(rows) if m.kind == "compaction"), None)


def _cut(view: ModelView, trigger: CompactionTrigger) -> int:
    """How many of the view's messages the summary replaces."""
    if trigger.through is not None:
        if trigger.through not in view.ids:
            raise ApplicationError("the summary's boundary left the context", non_retryable=True)
        return view.ids.index(trigger.through) + 1
    return view.ids.index(trigger.carried[0]) if trigger.carried else len(view.messages)


def _max_images(agent: AgentDefinition, config: CompactionConfig) -> int | None:
    """The images a request may carry: the setting's own limit, never above the model's."""
    limits = (config.max_images, agent.llm.max_images_per_request)
    return min((limit for limit in limits if limit is not None), default=None)


def image_cap(agent: AgentDefinition, config: CompactionConfig | None) -> int | None:
    """The limit a request is held under by dropping its oldest images, when it is."""
    if config is None or config.image_limit != "drop_oldest":
        return None
    return _max_images(agent, config)


def compaction_trigger(
    agent: AgentDefinition,
    config: CompactionConfig,
    model_view: ModelView,
    request: list[Message],
    prepared: list[Message],
    *,
    ahead: bool = False,
) -> CompactionTrigger | None:
    """Whether the request about to be sent crosses a limit, and what to carry if so.

    ``ahead`` measures against ``config.background`` of the image limit too, for a
    background summary, and names its boundary (``through``)."""
    fraction = config.background if ahead and config.background else config.threshold
    window = agent.llm.context_window_tokens
    # held under by dropping the oldest, never summarized for
    max_images = None if config.image_limit == "drop_oldest" else _max_images(agent, config)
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
            base=model_view.compaction_id,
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
        base=model_view.compaction_id,
    )
