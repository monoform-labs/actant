"""Activities that open, advance, and finalize agent runs."""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, replace
from typing import cast

from temporalio import activity
from temporalio.exceptions import ApplicationError, is_cancelled_exception

from actant.agents import AgentDefinition
from actant.infra.blocks import Block, CompactionBlock
from actant.infra.assets import AssetContext
from actant.llm.assets import prepare_messages
from actant.infra.temporal import heartbeating
from actant.llm.base import LLMClient
from actant.llm.errors import StreamCancelled
from actant.llm.messages import Message
from actant.runtime.cancellation import repair_calls
import actant.runtime.admission as admission
import actant.runtime.batches as batches
import actant.runtime.abandoned as abandoned
import actant.runtime.notes as notes
import actant.runtime.replies as replies
import actant.runtime.lineage as lineage
import actant.runtime.resources as resources
import actant.runtime.name_cleanup as name_cleanup
from actant.runtime.compaction import (
    SUMMARY_MAX_OUTPUT_TOKENS,
    ModelView,
    build_view,
    compaction_request,
    count_images,
    crossed_limits,
    drop_oldest_images,
    kept_ids,
    measure_request,
    pending_start,
)
from actant.runtime.events.runtime import RuntimeEvents
from actant.runtime.completion import RunCompletion
from actant.runtime.addresses import delivery_scope
from actant.runtime.notifications import (
    claim_delivery,
    verified_completion,
    record_completion,
    publish_claim,
)
from actant.runtime.gate import TurnStart
import actant.runtime.temporal.activities.budgets as budgets
import actant.runtime.temporal.activities.background as background
import actant.runtime.temporal.activities.turn_inputs as turn_inputs
from actant.runtime.interfaces.stores import LockedThread, RunIdReserved, ThreadProjections
import actant.runtime.temporal.activities.summary_jobs as summary_jobs
import actant.runtime.temporal.generations as generations
from actant.runtime.temporal.ownership import can_replace, owns_execution, worker_owns_run
from actant.runtime.temporal.activities.context import ActivityContext
from actant.runtime.temporal.binding import attempt as activity_attempt, bound_activity
from actant.runtime.temporal.activities.call_ids import allocate_calls, stored_calls
from actant.runtime.temporal.activities.decisions import (
    ContextChanged,
    decide,
    decision,
    preparing,
    previous_group_settled,
    require_revision,
    reserve_inputs,
    select_turn,
)
from actant.runtime.temporal.types import (
    ActivityName,
    CompactContextInput,
    CompactionConfig,
    CompactionOutcome,
    CompactionTrigger,
    ContextSummary,
    FinalizeRunInput,
    RunOutcome,
    RunTurnInput,
    StartRunInput,
    StartedRun,
    StoreSummaryInput,
    ToolCallSpec,
    TurnResult,
    UNREGISTERED_SUMMARIZER,
)
from actant.runtime.types.context import TurnContext
from actant.runtime.types.threads import AgentRun, AgentThread, RunStatus, ThreadStatus
from actant.infra.json_values import fingerprint
from actant.runtime.tool_grants import contract
from actant.tools.base import Tool, ToolSchema
from actant.tools.calls import ToolCallRecord

FINISH_REMINDER = (
    "<finish_required>\n"
    "This run ends only when you call `finish` with your summary and deliverable paths, "
    "or when a tool result is terminal. Call `finish` now, or keep working with your tools.\n"
    "</finish_required>"
)
STOPPED_WITHOUT_FINISHING = "stopped without finishing"

logger = logging.getLogger(__name__)


@dataclass
class _TurnAttempt:
    """One activity delivery can rebuild several model requests."""

    announced: bool = False
    checked: bool = False
    stream: RuntimeEvents | None = None


class _Phases:
    """Where a model turn's time before its call went: one line per turn, so a slow start
    (the thread's stores, the turn gate, its pictures, its listeners) names its cause."""

    def __init__(self) -> None:
        self.started = self.last = time.perf_counter()
        self.seconds: dict[str, float] = {}

    def end(self, phase: str) -> None:
        now = time.perf_counter()
        self.seconds[phase] = self.seconds.get(phase, 0.0) + now - self.last
        self.last = now

    def log(self, agent_id: str, turn_index: int) -> None:
        logger.info(
            "turn prepared agent=%s turn=%d seconds=%.3f %s",
            agent_id,
            turn_index,
            self.last - self.started,
            " ".join(f"{phase}={s:.3f}" for phase, s in self.seconds.items()),
        )


class RunActivities:
    """Activities for the lifecycle and LLM turns of an agent run."""

    def __init__(self, context: ActivityContext) -> None:
        self.context = context

    @activity.defn(name=ActivityName.START_RUN)
    async def start_run(self, payload: StartRunInput) -> StartedRun:
        """Create the run projection, and say how many turns this thread has had.

        The count is returned because the workflow cannot keep it any more. A
        thread now ends when its work is done and restarts on the next
        message, so anything held only in workflow memory resets -- and turn
        numbering that restarts at one repeats numbers within a thread. The
        store has the real count, and this activity already runs once before
        every run, so reading it here costs nothing extra.
        """
        if payload.summarizer is not None and payload.summarizer not in self.context.summarizers:
            # Configuration, not a run that failed: no run opens, and the workflow fails.
            raise ApplicationError(
                f"no summarizer named {payload.summarizer!r} is registered: "
                "CompactionConfig.summarizer names a client the worker registers "
                "(AgentRuntime(summarizers=...))",
                type=UNREGISTERED_SUMMARIZER,
                non_retryable=True,
            )
        async with self.context.stores.thread_transaction(
            payload.agent_id, payload.thread_id
        ) as tx:
            observed = await generations.current(tx)
            if (existing := await self._started(tx, payload)) is not None:
                return existing
        resolution_error = None
        try:
            agent = await self.context.agent(payload.agent_id, payload.thread_id)
            max_turns = max(1, agent.max_turns_per_thread)
        except ApplicationError as error:
            if not error.non_retryable:
                raise
            # An invalid definition is a terminal run, not an unprojected failed workflow.
            resolution_error = str(error)
            max_turns = max(1, payload.max_turns or 1)
        if payload.max_turns is not None:
            max_turns = min(max_turns, max(1, payload.max_turns))
        verified: generations.Generation | None = None
        turn_count = 0
        for _ in range(3):
            async with name_cleanup.opening(
                self.context.stores, payload.agent_id, payload.thread_id
            ) as tx:
                if tx is None:
                    return StartedRun(
                        turn_count,
                        max_turns,
                        "name-only cleanup requires confirmation",
                        conflict=True,
                    )
                if (existing := await self._started(tx, payload)) is not None:
                    return existing
                thread = await tx.threads.get(payload.agent_id, payload.thread_id)
                turn_count = thread.turn_count
                owner = await generations.current(tx)
                if thread.active_run_id is None:
                    if owner != observed and owner != verified:
                        break
                    return await self._acquire(tx, thread, payload, max_turns, resolution_error)
                if owner is None or owner.run_id != thread.active_run_id:
                    break
                if verified == owner:
                    return await self._acquire(
                        tx, thread, payload, max_turns, resolution_error, retire=owner
                    )
            # The original starter can publish while this worker is resolving.
            # Verify the new observation outside the lock and compare it again.
            if not await can_replace(owner):
                break
            verified = owner
        logger.warning(
            "actant.ownership.conflict agent=%s thread=%s run=%s",
            payload.agent_id,
            payload.thread_id,
            payload.run_id,
        )
        return StartedRun(turn_count, max_turns, "another run is active", conflict=True)

    async def _started(self, tx: LockedThread, payload: StartRunInput) -> StartedRun | None:
        saved = await generations.generation(tx, payload.run_id)
        if saved is None:
            if payload.opening is not None and not await admission.available(tx, payload.opening):
                thread = await tx.threads.get(payload.agent_id, payload.thread_id)
                return StartedRun(
                    thread.turn_count,
                    0,
                    skipped=True,
                    cancelled=await admission.all_cancelled(tx, payload.opening),
                )
            return None
        thread = await tx.threads.get(payload.agent_id, payload.thread_id)
        if (
            thread.active_run_id == payload.run_id
            and owns_execution(saved)
            and saved == await generations.current(tx)
        ):
            try:
                run = await tx.runs.get(payload.run_id)
            except KeyError:
                pass
            else:
                if _owns_run(thread, run):
                    if saved.started.opening is None:
                        selection = await tx.receipts.get("opening", payload.run_id)
                        if selection is not None:
                            original = await batches.restore(tx, selection, payload.run_id, [])
                            if original != payload.opening:
                                return replace(saved.started, opening=original)
                    return saved.started
        return StartedRun(
            thread.turn_count, saved.started.max_turns, "run is no longer active", conflict=True
        )

    async def _acquire(
        self,
        tx: LockedThread,
        thread: AgentThread,
        payload: StartRunInput,
        max_turns: int,
        error: str | None,
        *,
        retire: generations.Generation | None = None,
    ) -> StartedRun:
        available = await admission.available(tx, payload.opening) if payload.opening else []
        selected = await lineage.partition(tx, available)
        batch = selected.messages
        opening = await admission.opening_settings(tx, batch) or payload
        try:
            run = await tx.runs.create(
                payload.agent_id,
                payload.thread_id,
                run_id=payload.run_id,
                max_turns=max_turns,
            )
        except RunIdReserved:
            return StartedRun(thread.turn_count, max_turns, "run ID is reserved", conflict=True)
        if not _belongs_to(run, thread) or run.status != RunStatus.ACTIVE:
            return StartedRun(
                thread.turn_count, max_turns, "run is no longer active", conflict=True
            )
        if retire is not None and not await abandoned.retire(tx, thread, retire):
            raise ApplicationError(
                "inconsistent records for the previous owner", non_retryable=True
            )
        thread.active_run_id = payload.run_id
        thread.status = ThreadStatus.ACTIVE
        if opening.parent_thread_id and thread.parent_thread_id is None:
            thread.parent_thread_id = opening.parent_thread_id
        if opening.sandbox_id and thread.sandbox_id is None:
            thread.sandbox_id = opening.sandbox_id
        if opening.sandbox_access and thread.sandbox_access is None:
            thread.sandbox_access = opening.sandbox_access
        await tx.threads.update(thread)
        started = StartedRun(
            thread.turn_count,
            run.max_turns,
            error,
            opening=batch if payload.opening is not None and batch != payload.opening else None,
            claim_interleaved=True,
            deferred=selected.deferred,
        )
        info = bound_activity()
        owner = await generations.acquire(
            tx,
            payload.run_id,
            started,
            scope=delivery_scope(info.namespace, info.task_queue) if info else "",
            notify=self.context.run_completion_handler is not None,
            sandbox=generations.SandboxGrant.of(thread),
        )
        await lineage.assign(tx, owner, selected.parent)
        await replies.inherit(tx, owner, batch)
        await admission.claim(
            tx,
            batch,
            run_id=owner.run_id,
            generation=owner.number,
            execution_id=owner.execution_id,
        )
        # A null opening in the compact activity result means "use the
        # offered list". That is safe only when a retry offers the same list.
        if payload.opening is not None and started.opening is None:
            await tx.receipts.put(batches.selection("opening", owner.run_id, owner.run_id, batch))
        return started

    @activity.defn(name=ActivityName.RUN_TURN)
    async def run_turn(self, payload: RunTurnInput) -> TurnResult:
        """Invoke the LLM once and atomically persist its assistant turn.

        Attempted again only when its worker was lost (the workflow's
        ``_LOST_TURN_RETRY``): every failure in here is final, so a model error is
        never retried by Temporal. A later attempt picks up from what an earlier one
        stored: an answer already stored is not asked for again, and no inbound
        message is stored twice.
        """
        async with heartbeating():
            try:
                if (saved := await self._decision(payload, opening=True)) is not None:
                    return saved
                stored = (
                    await self.context.stores.messages.list_for_turn(
                        payload.agent_id, payload.thread_id, payload.turn_id
                    )
                    if activity_attempt() > 1
                    else []
                )
                attempt = _TurnAttempt()
                try:
                    for _ in range(3):
                        try:
                            return await self._run_turn(payload, stored, attempt)
                        except ContextChanged:
                            # No assistant or tool was committed. The previous
                            # provider request can still have spent real credit.
                            if (saved := await self._decision(payload)) is not None:
                                return saved
                            if attempt.stream is not None:
                                await attempt.stream.on_stream_reset()
                                attempt.stream = None
                                attempt.checked = False
                            payload = replace(
                                payload, admitted=True, compacted=False, summary=None
                            )
                    raise RuntimeError("context kept changing during the turn")
                except StreamCancelled as error:
                    raise ApplicationError("turn cancelled", non_retryable=True) from error
                except Exception as error:
                    if is_cancelled_exception(error):
                        raise
                    # An overlapping request may have committed during resolution,
                    # admission, asset preparation or the provider call.
                    if (saved := await self._decision(payload)) is not None:
                        return saved
                    raise
            except ApplicationError as error:
                if error.non_retryable:
                    raise
                raise ApplicationError(str(error), type=error.type, non_retryable=True) from error
            except Exception as error:  # noqa: BLE001 -- the activity boundary
                raise ApplicationError(
                    str(error), type=type(error).__name__, non_retryable=True
                ) from error

    async def _decision(
        self, payload: RunTurnInput, *, opening: bool = False
    ) -> TurnResult | None:
        async with self.context.stores.thread_transaction(
            payload.agent_id, payload.thread_id
        ) as tx:
            thread = await tx.threads.get(payload.agent_id, payload.thread_id)
            run = await tx.runs.get(payload.run_id)
            if (
                not _owns_run(thread, run)
                or not await worker_owns_run(tx, payload.run_id)
                or thread.turn_count
                not in (
                    payload.turn_index - 1,
                    payload.turn_index,
                )
            ):
                return _stale_turn(payload)
            closing = await tx.receipts.get("closing", run.id)
            starting = not closing and opening and _can_start(payload, thread, run)
            if starting:
                await budgets.validate_next(tx, payload, thread, run)
            saved = await decision(tx, payload, starting=starting)
            if closing and saved is None:
                return _cancelled_turn(payload)
            if starting and saved is None and not payload.new_messages:
                await notes.flush(tx)
            return saved

    async def _run_turn(
        self, payload: RunTurnInput, stored: list[Message], attempt: _TurnAttempt
    ) -> TurnResult:
        """The turn, after any inbound messages an earlier attempt ``stored``."""
        phases = _Phases()
        agent = await self.context.agent(payload.agent_id, payload.thread_id)
        phases.end("resolve")
        thread = await self.context.stores.threads.get_or_create(
            payload.agent_id, payload.thread_id
        )
        run = await self.context.stores.runs.get(payload.run_id)
        phases.end("load")
        events = self.context.events(
            thread, run_id=payload.run_id, turn_id=payload.turn_id, turn_index=payload.turn_index
        )

        if not _can_start(payload, thread, run) or any(m.role == "assistant" for m in stored):
            return await self._finish_turn(payload, agent, events)

        compaction = payload.context_compaction
        if payload.summary is not None and compaction is not None:
            # A background summary is ready: it is stored before this turn's
            # messages, so they land after its row.
            await self._store_summary(
                payload.agent_id,
                payload.thread_id,
                payload.run_id,
                payload.summary,
                compaction,
                turn_id=payload.turn_id,
                turn_index=payload.turn_index,
            )
            phases.end("summary")
        # A compacting thread measures before storing new messages, so that when
        # it compacts they land after the compaction row.
        measuring = compaction is not None and not payload.compacted
        inbound = turn_inputs.messages(payload)
        if not measuring:
            if not await self._append_inbound(payload, inbound, events):
                return await self._finish_turn(payload, agent, events)
            phases.end("inbound")

        # Compaction flags describe preparation. Eligibility can change
        # during the summary or after a discarded model response.
        if self.context.turn_gate is not None and not attempt.checked:
            if not await self._still_pending(payload):
                return await self._finish_turn(payload, agent, events)
            reason = await self.context.turn_gate(
                TurnStart(
                    agent_id=payload.agent_id,
                    thread_id=payload.thread_id,
                    run_id=payload.run_id,
                    turn_id=payload.turn_id,
                    turn_index=payload.turn_index,
                )
            )
            if reason is not None:
                if not isinstance(reason, str):
                    raise TypeError("TurnGate must return a string or None")
                # Persist the refusal with any deferred input. Another attempt
                # may already have committed an answer while the gate waited.
                if not await self._append_inbound(payload, inbound, events, refusal=reason):
                    return await self._finish_turn(payload, agent, events)
                return TurnResult(
                    turn_id=payload.turn_id,
                    turn_index=payload.turn_index,
                    stop_reason=reason,
                    held=True,
                )
            attempt.checked = True
            if not await self._still_pending(payload):
                return await self._finish_turn(payload, agent, events)
            phases.end("gate")

        model_view: ModelView | None = None
        deferred: list[Message] = []
        if compaction is None:
            # Exactly as before compaction existed; a compaction row, left by an
            # earlier setting, is never sent.
            history = await self.context.stores.messages.list_for_thread(
                payload.agent_id, payload.thread_id
            )
            view = [m for m in history if m.kind == "message"]
            source_ids = [m.id for m in view]
        else:
            rows = await self.context.stores.messages.list_for_model(
                payload.agent_id, payload.thread_id
            )
            model_view = build_view(rows)
            source_ids = [m.id for m in rows]
            view = model_view.messages
            if measuring and inbound:
                # An overlapping attempt may have written some inputs since
                # this attempt started. Count only what this snapshot includes.
                current = await self.context.stores.messages.list_for_turn(
                    payload.agent_id, payload.thread_id, payload.turn_id
                )
                if any(m.role == "assistant" for m in current):
                    return await self._finish_turn(payload, agent, events)
                visible = {m.id for m in rows}
                written = sum(m.role == "user" and m.id in visible for m in current)
                deferred = inbound[written:]
                view = view + deferred
        phases.end("history")
        messages = await self._prepare(
            view,
            payload.agent_id,
            payload.thread_id,
            payload.run_id,
            payload.turn_id,
            max_images=_dropping(agent, compaction),
        )
        phases.end("assets")
        ahead: CompactionTrigger | None = None
        if compaction is not None and model_view is not None and measuring:
            dropping = compaction.image_limit == "drop_oldest"
            trigger = _compaction_trigger(
                agent, compaction.threshold, model_view, view, messages, dropping=dropping
            )
            if trigger is not None:
                # An overlapping gate or answer may have won during preparation.
                if not await self._still_pending(
                    payload, revision=fingerprint(source_ids), trigger=trigger
                ):
                    return await self._finish_turn(payload, agent, events)
                return TurnResult(
                    turn_id=payload.turn_id,
                    turn_index=payload.turn_index,
                    compaction=trigger,
                )
            if compaction.background is not None:
                ahead = _compaction_trigger(
                    agent,
                    compaction.background,
                    model_view,
                    view,
                    messages,
                    ahead=True,
                    dropping=dropping,
                )
            if not await self._append_inbound(payload, inbound, events):
                return await self._finish_turn(payload, agent, events)
            phases.end("inbound")
        context = TurnContext(
            agent=agent,
            system_prompt=agent.persona,
            messages=messages,
            thread_id=payload.thread_id,
            turn_id=payload.turn_id,
            turn_index=payload.turn_index,
        )

        revision = fingerprint([*source_ids, *(m.id for m in deferred)])
        if self.context.event_sink is not None and not attempt.announced:
            if not await self._still_pending(payload, revision=revision):
                return await self._finish_turn(payload, agent, events)
            await events.on_turn_start(payload.turn_index, payload.turn_id)
            attempt.announced = True
        # A retry can finish during a slow gate, asset lookup or event callback.
        # Check again before spending another model request. A request already
        # in flight still needs the commit-time ownership check below.
        if not await self._still_pending(payload, revision=revision):
            return await self._finish_turn(payload, agent, events)
        phases.end("events")
        phases.log(payload.agent_id, payload.turn_index)
        attempt.stream = events
        offers: dict[str, str] = {}

        def observe(tool: Tool, schema: ToolSchema) -> None:
            offers[tool.name] = contract(tool, schema, agent=agent)

        assistant = await agent.complete(
            context.messages,
            events,
            on_offer=observe,
            final_turn=budgets.next_ordinal(payload, run) >= run.max_turns,
        )

        return await self._finish_turn(
            payload,
            agent,
            events,
            assistant,
            ahead,
            revision=revision,
            offers=offers,
        )

    async def _still_pending(
        self,
        payload: RunTurnInput,
        *,
        revision: str | None = None,
        trigger: CompactionTrigger | None = None,
    ) -> bool:
        async with self.context.stores.thread_transaction(
            payload.agent_id, payload.thread_id
        ) as tx:
            thread = await tx.threads.get(payload.agent_id, payload.thread_id)
            run = await tx.runs.get(payload.run_id)
            if not _can_start(payload, thread, run) or not await worker_owns_run(
                tx, payload.run_id
            ):
                return False
            if await tx.receipts.get("closing", run.id) or not await preparing(tx, payload):
                return False
            await budgets.validate_next(tx, payload, thread, run)
            if revision is not None:
                await require_revision(tx.messages, payload, revision)
            if trigger is not None:
                await summary_jobs.select(tx, payload, trigger)
            return True

    async def _finish_turn(
        self,
        payload: RunTurnInput,
        agent: AgentDefinition,
        events: RuntimeEvents,
        assistant: Message | None = None,
        ahead: CompactionTrigger | None = None,
        *,
        revision: str | None = None,
        offers: dict[str, str] | None = None,
    ) -> TurnResult:
        """Commit a fresh answer or recover the one that already won this turn."""
        reminded = False
        unconsumed = 0
        async with self.context.stores.thread_transaction(
            payload.agent_id, payload.thread_id
        ) as tx:
            thread = await tx.threads.get(payload.agent_id, payload.thread_id)
            run = await tx.runs.get(payload.run_id)
            if (
                not _owns_run(thread, run)
                or not await worker_owns_run(tx, payload.run_id)
                or thread.turn_count
                not in (
                    payload.turn_index - 1,
                    payload.turn_index,
                )
            ):
                return _stale_turn(payload)
            if (winner := await decision(tx, payload)) is not None:
                return winner
            if await tx.receipts.get("closing", run.id):
                return _cancelled_turn(payload)
            if not await reserve_inputs(tx, payload):
                return _stale_turn(payload)
            if run.stop_reason is not None:
                if thread.turn_count != payload.turn_index - 1:
                    return _stale_turn(payload)
                if (payload.compacted or payload.admitted) and payload.new_messages:
                    stored = await tx.messages.list_for_turn(
                        payload.agent_id, payload.thread_id, payload.turn_id
                    )
                    unconsumed = turn_inputs.unconsumed(payload, stored)
                return TurnResult(
                    payload.turn_id,
                    payload.turn_index,
                    stop_reason=run.stop_reason,
                    held=True,
                    unconsumed=unconsumed,
                )
            if assistant is None or thread.turn_count == payload.turn_index:
                # Re-read under the lock. The winner may have added a reminder
                # since the retry's first read, or finished during our model call.
                stored = await tx.messages.list_for_turn(
                    payload.agent_id, payload.thread_id, payload.turn_id
                )
                answer = max(
                    (i for i, m in enumerate(stored) if m.role == "assistant"), default=-1
                )
                if answer < 0:
                    return _stale_turn(payload)
                await admission.verify_batch(tx, payload.run_id, payload.new_messages)
                await select_turn(tx, payload)
                records = await stored_calls(tx, payload, stored[answer])
                unconsumed = turn_inputs.unconsumed(payload, stored[:answer])
                reminded = any(
                    m.role == "user" and m.content == FINISH_REMINDER for m in stored[answer + 1 :]
                )
                assistant = None
                ahead = None
            else:
                if revision is None:
                    raise ValueError("missing model input revision")
                await require_revision(tx.messages, payload, revision)
                assistant, records = await allocate_calls(tx, payload, assistant)
                await tx.messages.append_assistant(
                    payload.agent_id, payload.thread_id, payload.turn_id, assistant
                )
            await budgets.record(tx, payload, thread, run)
            result = await self._close_turn(tx, payload, agent, records, ahead, reminded=reminded)
            if result.summarize is not None:
                await summary_jobs.select(tx, payload, result.summarize, background=True)
            await decide(
                tx,
                payload,
                result,
                ordinal=run.turn_count,
                revision=revision,
                offers=offers if assistant is not None else None,
                unconsumed=unconsumed,
            )

        if assistant is not None:
            if self.context.event_sink is not None and not await self._current(
                payload, answered=True
            ):
                return _stale_turn(payload)
            await events.on_assistant_message(assistant)
            if self.context.event_sink is not None:
                # Any one publication can outlive the run. The store lock
                # must never span a listener or the model call.
                for record in records:
                    if not await self._current(payload, answered=True):
                        return _stale_turn(payload)
                    await events.on_tool_call(record.id, record.name, record.args)
                if (records or result.reminded or ahead) and not await self._current(
                    payload, answered=True
                ):
                    return _stale_turn(payload)
        else:
            logger.info(
                "actant.turn.resumed agent=%s thread=%s turn=%s tool_calls=%d",
                payload.agent_id,
                payload.thread_id,
                payload.turn_index,
                len(records),
            )
        if result.reminded and not reminded:
            await events.on_user_message(FINISH_REMINDER)
        return replace(result, unconsumed=unconsumed) if unconsumed else result

    async def _current(self, payload: RunTurnInput, *, answered: bool) -> bool:
        """Check between publications. No listener runs under this lock."""
        async with self.context.stores.thread_transaction(
            payload.agent_id, payload.thread_id
        ) as tx:
            thread = await tx.threads.get(payload.agent_id, payload.thread_id)
            expected = payload.turn_index if answered else payload.turn_index - 1
            if thread.turn_count != expected or thread.active_run_id != payload.run_id:
                return False
            try:
                run = await tx.runs.get(payload.run_id)
            except KeyError:
                return False
            return _owns_run(thread, run) and await worker_owns_run(tx, payload.run_id)

    async def _close_turn(
        self,
        tx: ThreadProjections,
        payload: RunTurnInput,
        agent: AgentDefinition,
        records: list[ToolCallRecord],
        ahead: CompactionTrigger | None,
        *,
        reminded: bool,
    ) -> TurnResult:
        """The turn's result once its answer is stored; ``reminded`` when the finish
        reminder already is too."""
        if not records and agent.completion == "terminal":
            # A task agent does not end by silence. Once: remind it, persisted
            # so the transcript (and any replay) shows the nudge. Twice: the
            # run ends, and the reason says why.
            if payload.text_only_turns == 0:
                if not reminded:
                    await tx.messages.append_user(
                        payload.agent_id,
                        payload.thread_id,
                        FINISH_REMINDER,
                        turn_id=payload.turn_id,
                    )
                return TurnResult(
                    turn_id=payload.turn_id,
                    turn_index=payload.turn_index,
                    reminded=True,
                    summarize=ahead,
                )
            return TurnResult(
                turn_id=payload.turn_id,
                turn_index=payload.turn_index,
                stop_reason=STOPPED_WITHOUT_FINISHING,
                summarize=ahead,
            )

        return TurnResult(
            turn_id=payload.turn_id,
            turn_index=payload.turn_index,
            tool_calls=[
                ToolCallSpec(
                    id=record.id,
                    group_id=record.group_id,
                    run_id=record.run_id,
                    turn_id=record.turn_id,
                    turn_index=record.turn_index,
                    name=record.name,
                )
                for record in records
            ],
            summarize=ahead,
        )

    @activity.defn(name=ActivityName.COMPACT_CONTEXT)
    async def compact_context(self, payload: CompactContextInput) -> CompactionOutcome | None:
        """Summarize the model's view before the carried turn, on the agent's own model
        with no tools, and append the compaction row. No stored message changes.

        The summary call carries at most what the last request carried, so it is
        under the image limit, and its output is capped to the window's margin. If
        the call fails the activity fails, retryable, and the thread keeps its full
        context. If another attempt already decided the turn, return without
        writing a summary. The following run_turn recovers that decision.
        """
        key = summary_jobs.job_id(payload)
        if (saved := await self._summary_result(payload, key)) is not None:
            return saved
        if not await self._needs_summary(payload):
            return None
        try:
            summary = await self._summarize(payload, foreground=True)
            if not await self._needs_summary(payload):
                return await self._summary_result(payload, key)
            # A direct writer can change the kept suffix during preparation.
            # Rebuild it once on the new view without a second model request.
            for _ in range(2):
                outcome = await self._store_summary(
                    payload.agent_id,
                    payload.thread_id,
                    payload.run_id,
                    summary,
                    payload.config,
                    turn_id=payload.turn_id,
                    turn_index=payload.turn_index,
                    foreground=payload,
                )
                if outcome is not None:
                    return outcome
                if (saved := await self._summary_result(payload, key)) is not None:
                    return saved
                if not await self._needs_summary(payload):
                    return None
        except Exception as error:
            if is_cancelled_exception(error):
                raise
            if (saved := await self._summary_result(payload, key)) is not None:
                return saved
            if isinstance(error, ApplicationError) and error.type == "StaleCompaction":
                return None
            if await self._needs_summary(payload):
                raise
            return None
        return None

    async def _summary_result(
        self, payload: CompactContextInput, key: str
    ) -> CompactionOutcome | None:
        async with self.context.stores.thread_transaction(
            payload.agent_id, payload.thread_id
        ) as tx:
            return await summary_jobs.outcome(tx, key)

    async def _needs_summary(self, payload: CompactContextInput) -> bool:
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

    async def _require_summary(self, payload: CompactContextInput, *, foreground: bool) -> None:
        if not foreground:
            async with self.context.stores.thread_transaction(
                payload.agent_id, payload.thread_id
            ) as tx:
                await background.require_job(tx, payload)
            return
        if not await self._needs_summary(payload):
            raise ApplicationError(
                "summary owner changed", type="StaleCompaction", non_retryable=True
            )

    @activity.defn(name=ActivityName.SUMMARIZE_CONTEXT)
    async def summarize_context(self, payload: CompactContextInput) -> ContextSummary:
        """Write a summary of everything through the trigger's boundary, beside the
        turns, and store nothing: the workflow stores it at a turn boundary."""
        await self._require_summary(payload, foreground=False)
        summary = await self._summarize(payload)
        async with self.context.stores.thread_transaction(
            payload.agent_id, payload.thread_id
        ) as tx:
            await background.issue(tx, payload, summary)
        return summary

    @activity.defn(name=ActivityName.STORE_SUMMARY)
    async def store_summary(self, payload: StoreSummaryInput) -> None:
        """Store a ready background summary while no run is open."""
        await self._store_summary(
            payload.agent_id,
            payload.thread_id,
            payload.run_id,
            payload.summary,
            payload.config,
        )

    async def _summarize(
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
        request = await self._prepare(
            compaction_request(
                view.messages[:cut], instructions, config.prompt, images=config.images
            ),
            payload.agent_id,
            payload.thread_id,
            payload.run_id,
            payload.turn_id,
            max_images=_dropping(agent, config),
        )
        measure = measure_request(agent.persona, request, usage_from=view.usage_from)
        llm = self._summarizer(agent, config, measure.tokens, count_images(request))
        fast = llm is not agent.llm or config.summary_tokens is not None
        reason = "it ran into the cap"
        await self._require_summary(payload, foreground=foreground)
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
            await self._require_summary(payload, foreground=foreground)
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
            request = await self._prepare(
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
                max_images=_dropping(agent, config),
            )
            await self._require_summary(payload, foreground=foreground)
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
        window = _client_limit(llm, "context_window_tokens")
        max_images = _client_limit(llm, "max_images_per_request")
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

        window = _client_limit(llm, "context_window_tokens")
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

    async def _store_summary(
        self,
        agent_id: str,
        thread_id: str,
        run_id: str,
        summary: ContextSummary,
        config: CompactionConfig,
        *,
        turn_id: str | None = None,
        turn_index: int | None = None,
        foreground: CompactContextInput | None = None,
    ) -> CompactionOutcome | None:
        """Append the compaction row for ``summary``. It replaces the messages through
        its boundary; every message the model sees after the boundary is kept, with
        the latest one of each ``keep`` tag before it. ``None``, storing nothing, when
        the context was compacted since the summary started."""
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
        prepared = await self._prepare(fresh.messages, agent_id, thread_id, run_id, turn_id or "")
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

    async def _append_inbound(
        self,
        payload: RunTurnInput,
        inbound: list[Message],
        events: RuntimeEvents,
        *,
        refusal: str | None = None,
    ) -> bool:
        """Store the missing suffix and any gate decision unless a result already won."""
        if not inbound and refusal is None:
            return True
        async with self.context.stores.thread_transaction(
            payload.agent_id, payload.thread_id
        ) as tx:
            thread = await tx.threads.get(payload.agent_id, payload.thread_id)
            run = await tx.runs.get(payload.run_id)
            if not _can_start(payload, thread, run) or not await worker_owns_run(
                tx, payload.run_id
            ):
                return False
            if await tx.receipts.get("closing", run.id):
                return False
            await budgets.validate_next(tx, payload, thread, run)
            stored = await tx.messages.list_for_turn(
                payload.agent_id, payload.thread_id, payload.turn_id
            )
            if any(m.role == "assistant" for m in stored):
                return False
            if not await reserve_inputs(tx, payload):
                return False
            users = turn_inputs.prefix(stored, inbound)
            pending = inbound[len(users) :]
            for incoming, written in zip(inbound, users, strict=False):
                incoming.id = written.id
            for index, message in enumerate(pending, start=len(users)):
                appended = await tx.messages.append_user(
                    payload.agent_id,
                    payload.thread_id,
                    cast(str | list[Block], message.content),
                    tag=message.tag,
                    turn_id=payload.turn_id,
                )
                message.id = appended.id
                await notes.projected(tx, payload.new_messages[index], appended.id)
            if inbound:
                # Keep the opening before any later passive updates. Measuring
                # turns recheck the context and remeasure before the model call.
                await notes.flush(tx)
            if refusal is not None:
                # Finalization still owns the status transition and callbacks.
                run.stop_reason = refusal
                await tx.runs.update(run)
                await decide(
                    tx,
                    payload,
                    TurnResult(
                        payload.turn_id, payload.turn_index, stop_reason=refusal, held=True
                    ),
                    ordinal=run.turn_count,
                )
        if pending and self.context.event_sink is not None:
            if not await self._current(payload, answered=False):
                return False
            for message in pending:
                await events.on_user_message(cast(str | list[Block], message.content))
                if not await self._current(payload, answered=False):
                    return False
        return True

    async def _prepare(
        self,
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
        if self.context.message_preprocessor is not None:
            messages = await self.context.message_preprocessor(messages)
        if max_images is not None:
            messages = drop_oldest_images(messages, max_images)
        return await prepare_messages(
            messages,
            self.context.assets,
            AssetContext(agent_id, thread_id, run_id, turn_id),
        )

    @activity.defn(name=ActivityName.FINALIZE_RUN)
    async def finalize_run(self, payload: FinalizeRunInput) -> bool:
        """Close a run and repair cancelled calls. True when a completion handler is still to
        be told, by ``notify_run_completed``; with none, observers are notified here."""
        return await self.close_run(payload, emit=True)

    async def close_run(self, payload: FinalizeRunInput, *, emit: bool) -> bool:
        """Commit the terminal state. Local shutdown defers observers until after cleanup."""
        status = _run_status(payload.outcome)
        async with self.context.stores.thread_transaction(
            payload.agent_id, payload.thread_id
        ) as tx:
            thread = await tx.threads.get(payload.agent_id, payload.thread_id)
            run_id = payload.run_id
            if (
                thread.active_run_id not in (None, run_id)
                or await generations.latest_run_id(tx, thread) != run_id
                or not await worker_owns_run(tx, run_id)
            ):
                return False
            try:
                run = await tx.runs.get(run_id)
            except KeyError:
                pending = await tx.receipts.get("completion", run_id)
                if pending is not None:
                    return (
                        pending.state == "pending"
                        and self.context.run_completion_handler is not None
                    )
                if thread.active_run_id != run_id or not await generations.generation(tx, run_id):
                    return False
                # The generation and active pointer agree. Close its obligations
                # conservatively when the mutable projection has been pruned.
                run = None
                if status not in (RunStatus.FAILED, RunStatus.CANCELLED):
                    payload = replace(
                        payload,
                        outcome=RunOutcome.FAILED.value,
                        stop_reason="active run projection missing",
                    )
                    status = RunStatus.FAILED
            if run is not None and not _belongs_to(run, thread):
                return False
            if run is not None and run.status == RunStatus.CANCELLED:
                # The public API can commit cancellation before the workflow
                # observes it. Only the workflow schedules the notification.
                payload = replace(payload, outcome=RunOutcome.CANCELLED.value)
            elif run is not None and run.status not in (RunStatus.ACTIVE, status):
                # A stop can interrupt a notification retry after the outcome
                # committed. Resume only an undelivered, unclaimed obligation.
                pending = await tx.receipts.get("completion", run.id)
                return (
                    status == RunStatus.CANCELLED
                    and pending is not None
                    and pending.state == "pending"
                    and self.context.run_completion_handler is not None
                )
            if run is None or run.status == RunStatus.ACTIVE:
                if status in (
                    RunStatus.IDLE,
                    RunStatus.EXHAUSTED,
                ) and not await previous_group_settled(tx, run_id):
                    status = RunStatus.FAILED
                    payload = replace(
                        payload,
                        outcome=RunOutcome.FAILED.value,
                        stop_reason="tool group is incomplete",
                    )
                if status in (RunStatus.CANCELLED, RunStatus.FAILED):
                    await repair_calls(
                        tx,
                        thread,
                        await tx.tool_calls.get_by_run(run_id),
                        run_id=run_id,
                        cancelled=status == RunStatus.CANCELLED,
                        reason=payload.stop_reason,
                    )
                if run is not None:
                    await tx.runs.finish(run_id, status, stop_reason=payload.stop_reason)
            else:
                payload = replace(payload, stop_reason=run.stop_reason)
            if payload.outcome == RunOutcome.CANCELLED.value:
                await resources.request_release(tx, run_id)
            event = await record_completion(
                tx,
                run_id,
                payload.outcome,
                payload.stop_reason,
                notify=self.context.run_completion_handler is not None,
            )
            if thread.active_run_id == run_id:
                thread.active_run_id = None
                thread.status = _thread_status(payload.outcome)
                await tx.threads.update(thread)
                await replies.at_close(tx, run_id, payload.outcome)

        if self.context.run_completion_handler is not None:
            return event.state == "pending"
        if emit:
            await self._on_complete(thread, payload)
        return False

    @activity.defn(name=ActivityName.NOTIFY_RUN_COMPLETED)
    async def notify_run_completed(self, payload: FinalizeRunInput) -> None:
        """Tell the completion handler of a finalized run, then observers.

        A regular activity, not a local one: the handler may message this thread, and a
        message landing in the workflow task that stops the thread fails that task, which
        would run a local activity, and so the handler, again.
        """
        await self.deliver_completion(
            payload.agent_id, payload.thread_id, payload.run_id, legacy=payload
        )

    async def deliver_completion(
        self,
        agent_id: str,
        thread_id: str,
        run_id: str,
        *,
        legacy: FinalizeRunInput | None = None,
        due_by: float | None = None,
        scope: str | None = None,
        delivery_timeout: float | None = None,
    ) -> bool:
        """Claim a pending notification and acknowledge only the claiming attempt."""
        handler = self.context.run_completion_handler
        if handler is None:
            return False
        stores = self.context.stores
        info = bound_activity()
        timeout = info.start_to_close_timeout if info else None
        if delivery_timeout is None:
            delivery_timeout = timeout.total_seconds() if timeout else 600.0
        lease = delivery_timeout + 5
        async with stores.thread_transaction(agent_id, thread_id) as tx:
            owner = await generations.generation(tx, run_id)
            # The direct workflow callback belongs to its original execution.
            # A later scoped recovery may run after that execution has closed.
            if scope is None and owner and not owns_execution(owner):
                return False
            event = await tx.receipts.get("completion", run_id)
            try:
                run = await tx.runs.get(run_id)
            except KeyError:
                run = None
            if run and (run.agent_id, run.thread_id) != (agent_id, thread_id):
                return False
            if event is None and legacy is not None and owner is None:
                # A notification scheduled by a worker before receipt storage.
                if run is None or legacy.outcome not in set(RunOutcome):
                    return False
                outcome = legacy.outcome
                if run.status == RunStatus.CANCELLED:
                    outcome = RunOutcome.CANCELLED.value
                elif run.status != _run_status(outcome):
                    return False
                event = await record_completion(tx, run_id, outcome, run.stop_reason, notify=True)
            if event is None or (scope is not None and event.scope != scope):
                return False
            payload = verified_completion(tx, event, owner)
            if payload is None or (run is None and owner is None):
                return False
            if run is not None and (
                run.status != _run_status(payload.outcome)
                or run.stop_reason != payload.stop_reason
            ):
                return False
            claim = await claim_delivery(tx, event, lease_seconds=lease, due_by=due_by)
            if claim is None:
                return False
            thread = await tx.threads.get(agent_id, thread_id)
        if not await publish_claim(stores, agent_id, thread_id, claim, lambda: handler(payload)):
            return False
        await self._on_complete(thread, payload)
        return True

    async def observe_completion(self, event: RunCompletion) -> None:
        """Publish the verified local winner after any required cleanup has completed."""
        thread = await self.context.stores.threads.get(event.agent_id, event.thread_id)
        await self._on_complete(thread, event)

    async def _on_complete(
        self, thread: AgentThread, payload: FinalizeRunInput | RunCompletion
    ) -> None:
        await self.context.events(thread, run_id=payload.run_id).on_complete(
            success=payload.outcome == RunOutcome.COMPLETED.value,
            reason=payload.stop_reason if payload.stop_reason is not None else payload.outcome,
            message="",
        )


def _provider_limit(agent: AgentDefinition, name: str) -> int | None:
    """A limit the model client declares, when it does (``LLMClient`` does not require it)."""
    value = getattr(agent.llm, name, None)
    return value if isinstance(value, int) and not isinstance(value, bool) and value > 0 else None


def _client_limit(llm: LLMClient, name: str) -> int | None:
    value = getattr(llm, name, None)
    return value if isinstance(value, int) and not isinstance(value, bool) and value > 0 else None


def _limits(agent: AgentDefinition) -> tuple[int | None, int | None]:
    return (
        _provider_limit(agent, "context_window_tokens"),
        _provider_limit(agent, "max_images_per_request"),
    )


def _dropping(agent: AgentDefinition, config: CompactionConfig | None) -> int | None:
    """The image limit a request is held under by dropping its oldest images, when the
    setting says so and the model declares one."""
    if config is None or config.image_limit != "drop_oldest":
        return None
    return _provider_limit(agent, "max_images_per_request")


def _compaction_trigger(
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


def _belongs_to(run: AgentRun, thread: AgentThread) -> bool:
    return (run.agent_id, run.thread_id) == (thread.agent_id, thread.id)


def _owns_run(thread: AgentThread, run: AgentRun) -> bool:
    return (
        _belongs_to(run, thread)
        and thread.active_run_id == run.id
        and thread.status == ThreadStatus.ACTIVE
        and run.status == RunStatus.ACTIVE
    )


def _can_start(
    payload: RunTurnInput | CompactContextInput, thread: AgentThread, run: AgentRun
) -> bool:
    return (
        _owns_run(thread, run)
        and run.stop_reason is None
        and thread.turn_count == payload.turn_index - 1
    )


async def _active_summary(
    tx: LockedThread, thread: AgentThread, run_id: str, turn_id: str, turn_index: int | None
) -> bool:
    """Check a foreground write or a background result being applied by the next turn."""
    if thread.active_run_id != run_id or thread.turn_count + 1 != turn_index:
        return False
    run = await tx.runs.get(run_id)
    if (
        not _owns_run(thread, run)
        or run.stop_reason is not None
        or not await worker_owns_run(tx, run_id)
    ):
        return False
    if await tx.receipts.get("closing", run_id):
        return False
    head = await tx.receipts.get("turn_head", run_id)
    # A compaction requested before the upgrade has no head yet.
    return head is None or (head.position, head.data["turn_id"]) == (turn_index, turn_id)


def _cancelled_turn(payload: RunTurnInput) -> TurnResult:
    return TurnResult(payload.turn_id, payload.turn_index, stop_reason="cancelled", cancelled=True)


def _stale_turn(payload: RunTurnInput) -> TurnResult:
    logger.info(
        "actant.turn.stale agent=%s thread=%s run=%s turn=%s",
        payload.agent_id,
        payload.thread_id,
        payload.run_id,
        payload.turn_index,
    )
    return TurnResult(payload.turn_id, payload.turn_index, stop_reason="run is no longer active")


def _run_status(outcome: str) -> RunStatus:
    return {
        RunOutcome.COMPLETED.value: RunStatus.IDLE,
        RunOutcome.EXHAUSTED.value: RunStatus.EXHAUSTED,
        RunOutcome.FAILED.value: RunStatus.FAILED,
        RunOutcome.CANCELLED.value: RunStatus.CANCELLED,
    }[outcome]


def _thread_status(outcome: str) -> ThreadStatus:
    return {
        RunOutcome.FAILED.value: ThreadStatus.FAILED,
        RunOutcome.CANCELLED.value: ThreadStatus.CANCELLED,
    }.get(outcome, ThreadStatus.IDLE)
