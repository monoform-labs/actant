"""Prepare and publish a summary only while its selected job still owns the boundary."""

from __future__ import annotations

import logging
import time
from dataclasses import replace

from temporalio.exceptions import ApplicationError

from actant.agents import AgentDefinition
from actant.infra.blocks import CompactionBlock
from actant.llm.base import LLMClient
from actant.llm.messages import Message
from actant.runtime.compaction import (
    SUMMARY_MAX_OUTPUT_TOKENS,
    build_view,
    compaction_request,
    count_images,
    kept_ids,
    measure_request,
)
import actant.runtime.temporal.activities.background as background
from actant.runtime.interfaces.stores import LockedThread
import actant.runtime.temporal.activities.summary_jobs as summary_jobs
from actant.runtime.temporal.ownership import (
    is_active_run,
    worker_owns_run,
)
import actant.runtime.temporal.activities.model_requests as model_requests
from actant.runtime.temporal.activities.context import ActivityContext
from actant.runtime.temporal.binding import bound_activity
from actant.runtime.temporal.types import (
    CompactContextInput,
    CompactionConfig,
    CompactionOutcome,
    ContextSummary,
    RunTurnInput,
    StoreSummaryInput,
    UNREGISTERED_SUMMARIZER,
)
from actant.runtime.types.threads import AgentThread, ThreadStatus

logger = logging.getLogger("actant.runtime.temporal.activities.runs")


class SummaryWriter:
    def __init__(self, context: ActivityContext) -> None:
        self.context = context

    async def outcome(self, payload: CompactContextInput, key: str) -> CompactionOutcome | None:
        async with self.context.stores.thread_transaction(
            payload.agent_id, payload.thread_id
        ) as tx:
            return await summary_jobs.outcome(tx, key)

    async def needed(self, payload: CompactContextInput) -> bool:
        async with self.context.stores.thread_transaction(
            payload.agent_id, payload.thread_id
        ) as tx:
            thread = await tx.threads.get(payload.agent_id, payload.thread_id)
            return await summary_jobs.selected(
                tx,
                payload.run_id,
                payload.turn_id,
                summary_jobs.job_id(payload),
                legacy=payload.trigger.source_revision is None,
            ) and await _active_summary(
                tx, thread, payload.run_id, payload.turn_id, payload.turn_index
            )

    async def require(self, payload: CompactContextInput, *, foreground: bool) -> None:
        if not foreground:
            async with self.context.stores.thread_transaction(
                payload.agent_id, payload.thread_id
            ) as tx:
                await background.require_job(tx, payload)
            return
        if not await self.needed(payload):
            raise ApplicationError(
                "summary owner changed", type="StaleCompaction", non_retryable=True
            )

    async def generate(
        self, payload: CompactContextInput, *, foreground: bool = False
    ) -> ContextSummary:
        """One call with no tools, on the configured summarizer or the agent's own model,
        summarizing the view through the trigger's boundary (``through``, else before
        ``carried``)."""
        trigger = payload.trigger
        agent = await self.context.agent(payload.agent_id, payload.thread_id)
        view = build_view(
            await self.context.stores.messages.list_for_model(payload.agent_id, payload.thread_id)
        )
        cut = summary_jobs.boundary(view, trigger)
        through = view.ids[cut - 1]
        if through is None:
            raise ApplicationError("nothing to summarize", non_retryable=True)
        config = payload.config
        instructions = self.context.compaction_instructions
        if config.summary_tokens is not None:
            # Half the cap in words: on a context dense with ids and numbers a word is
            # about a token, and a summary asked for 3/4 of the cap in words reached 98% of
            # it (3,910 of 4,000), close to being cut short and written again whole.
            length = (
                f"Fit the summary in about {config.summary_tokens // 2} words: lists over "
                "prose, every open item and key fact kept, nothing narrated."
            )
            instructions = f"{instructions}\n\n{length}" if instructions else length
        request = await model_requests.prepare(
            self.context,
            compaction_request(
                view.messages[:cut], instructions, config.prompt, images=config.images
            ),
            payload.agent_id,
            payload.thread_id,
            payload.run_id,
            payload.turn_id,
            max_images=model_requests.image_cap(agent, config),
        )
        measure = measure_request(agent.persona, request, usage_from=view.usage_from)
        llm = self._summarizer(agent, config, measure.tokens, count_images(request))
        fast = llm is not agent.llm or config.summary_tokens is not None
        reason = "it ran into the cap"
        await self.require(payload, foreground=foreground)
        try:
            summary = await self._summary_call(
                agent, llm, request, measure.tokens, config.summary_tokens
            )
        except ApplicationError as error:
            if not fast:
                raise
            # A provider may refuse an answer that reaches the cap rather than return it.
            summary, reason = None, type(error.__cause__ or error).__name__
        if summary is None:
            await self.require(payload, foreground=foreground)
            # Cut short at the cap, or the summarizer failed: written again, whole, on the
            # agent's own model with the default cap.
            logger.warning(
                "actant.compaction.summary_retried agent=%s thread=%s model=%s cap=%s why=%s",
                agent.id,
                payload.thread_id,
                llm.model_id,
                config.summary_tokens,
                reason,
            )
            request = await model_requests.prepare(
                self.context,
                compaction_request(
                    view.messages[:cut],
                    self.context.compaction_instructions,
                    config.prompt,
                    images=config.images,
                ),
                payload.agent_id,
                payload.thread_id,
                payload.run_id,
                payload.turn_id,
                max_images=model_requests.image_cap(agent, config),
            )
            await self.require(payload, foreground=foreground)
            summary = await self._summary_call(agent, agent.llm, request, measure.tokens, None)
        if not summary:
            raise ApplicationError("the summary call returned no summary", non_retryable=True)
        # Older triggers did not snapshot a boundary. Carry what this
        # worker actually summarized through the final retention check.
        if trigger.source_revision is None:
            trigger = replace(
                trigger, through=through, source_revision=summary_jobs.source_revision(view, cut)
            )
        return ContextSummary(
            summary=summary, through=through, base=view.compaction_id, trigger=trigger
        )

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
                type=UNREGISTERED_SUMMARIZER,
                non_retryable=True,
            )
        window = model_requests.client_limit(llm, "context_window_tokens")
        max_images = model_requests.client_limit(llm, "max_images_per_request")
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

        window = model_requests.client_limit(llm, "context_window_tokens")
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
            raise ApplicationError(f"the summary call failed: {exc}") from exc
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

    async def publish(
        self,
        payload: RunTurnInput | CompactContextInput | StoreSummaryInput,
        summary: ContextSummary,
    ) -> CompactionOutcome | None:
        """Append the compaction row for ``summary``. It replaces the messages through
        its boundary; every message the model sees after the boundary is kept, with
        the latest one of each ``keep`` tag before it. ``None``, storing nothing, when
        the context was compacted since the summary started."""
        agent_id, thread_id, run_id = payload.agent_id, payload.thread_id, payload.run_id
        config = (
            payload.context_compaction if isinstance(payload, RunTurnInput) else payload.config
        )
        if config is None:
            return None
        turn_id = None if isinstance(payload, StoreSummaryInput) else payload.turn_id
        turn_index = None if isinstance(payload, StoreSummaryInput) else payload.turn_index
        foreground = payload if isinstance(payload, CompactContextInput) else None
        job = summary_jobs.job_id(foreground) if foreground is not None else None
        # Check signals before any asset or host work. Local idle writers
        # also have to present the proof under the commit lock below.
        if job is None and (turn_id is not None or bound_activity() is not None):
            async with self.context.stores.thread_transaction(agent_id, thread_id) as tx:
                if not await background.issued(tx, run_id, summary, config):
                    return None
        rows = await self.context.stores.messages.list_for_model(agent_id, thread_id)
        latest = next((m.id for m in reversed(rows) if m.kind == "compaction"), None)
        if latest != summary.base:
            logger.info(
                "actant.compaction.stale agent=%s thread=%s base=%s latest=%s",
                agent_id,
                thread_id,
                summary.base,
                latest,
            )
            return None
        if summary.trigger.source_revision is not None:
            source = build_view(rows)
            if (
                summary.through not in source.ids
                or summary_jobs.source_revision(source, source.ids.index(summary.through) + 1)
                != summary.trigger.source_revision
            ):
                return None
        # The one full-history read: the latest message of each kept tag may be
        # older than any compaction since.
        history = await self.context.stores.messages.list_for_thread(agent_id, thread_id)
        ids = [m.id for m in history]
        if summary.through not in ids:
            return None
        before = ids.index(summary.through) + 1
        visible = {m.id for m in rows if m.kind == "message"}
        chosen = {
            *kept_ids(history, before, config.keep),
            *(i for i in ids[before:] if i in visible),
        }
        kept = sorted(chosen, key=ids.index)
        trigger = summary.trigger
        block = CompactionBlock(
            summary=summary.summary,
            kept=[i for i in kept if i is not None],
            reason=trigger.reason,
            tokens_before=trigger.tokens,
            images_before=trigger.images,
            tokens_after=0,
            images_after=0,
        )
        row = Message(role="user", content=[block], kind="compaction")
        fresh = build_view([*(m for m in history if m.id in chosen), row])
        prepared = await model_requests.prepare(
            self.context, fresh.messages, agent_id, thread_id, run_id, turn_id or ""
        )
        agent = await self.context.agent(agent_id, thread_id)
        after = measure_request(agent.persona, fresh.messages, usage_from=fresh.usage_from)
        block = block.model_copy(
            update={"tokens_after": after.tokens, "images_after": count_images(prepared)}
        )
        async with self.context.stores.thread_transaction(agent_id, thread_id) as tx:
            if job is not None and (saved := await summary_jobs.outcome(tx, job)) is not None:
                return saved
            if job is None and not await background.issued(tx, run_id, summary, config):
                return None
            thread = await tx.threads.get(agent_id, thread_id)
            if turn_id is not None:
                if not await _active_summary(tx, thread, run_id, turn_id, turn_index):
                    return None
                if (
                    foreground is not None
                    and job is not None
                    and not await summary_jobs.selected(
                        tx, run_id, turn_id, job, legacy=foreground.trigger.source_revision is None
                    )
                ):
                    return None
            elif thread.active_run_id is not None or thread.status == ThreadStatus.CANCELLED:
                return None  # The background writer lost the idle boundary.
            # Asset preparation runs outside the lock. Never publish a kept
            # list that would hide newer messages or overwrite another summary.
            current = await tx.messages.context_ids(agent_id, thread_id, compact=True)
            if current != [m.id for m in rows]:
                return None
            # A tagged asset hidden by the previous summary can disappear
            # without changing the current model view.
            if config.keep and await tx.messages.context_ids(
                agent_id, thread_id, compact=False
            ) != [m.id for m in history if m.kind == "message"]:
                return None
            record = await tx.messages.append_compaction(agent_id, thread_id, block)
            result = CompactionOutcome(record.id, block.tokens_after, block.images_after)
            if job is not None:
                await summary_jobs.commit(tx, job, result)
        events = self.context.events(thread, run_id=run_id, turn_id=turn_id, turn_index=turn_index)
        await events.on_context_compacted(record.id, block)
        return result


async def _active_summary(
    tx: LockedThread, thread: AgentThread, run_id: str, turn_id: str, turn_index: int | None
) -> bool:
    """Check a foreground write or a background result being applied by the next turn."""
    if thread.active_run_id != run_id or thread.turn_count + 1 != turn_index:
        return False
    run = await tx.runs.get(run_id)
    if (
        not is_active_run(thread, run)
        or run.stop_reason is not None
        or not await worker_owns_run(tx, run_id)
    ):
        return False
    if await tx.receipts.get("closing", run_id):
        return False
    head = await tx.receipts.get("turn_head", run_id)
    # A compaction requested before the upgrade has no head yet.
    return head is None or (head.position, head.data["turn_id"]) == (turn_index, turn_id)
