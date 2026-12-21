"""Workflow definitions for the Actant Temporal runtime.

One ``AgentThreadWorkflow`` execution per ``(agent_id, thread_id)``.
The workflow id encodes the thread. Executions close when the inbox is empty;
a later message starts another execution with the same logical id. Commands
(send a message, cancel) flow through Temporal.

The workflow is a thin orchestrator. It:

1. Receives ``inbound`` signals (user messages) into an in-memory inbox.
2. For each agent run: drains the inbox and advances through turns until the model
   stops emitting tool_calls or the turn budget is exhausted. With
   ``interleave_inbox`` it also drains before each later turn, so a message
   sent mid-run reaches the model on the next turn.
3. For each turn's tool_calls: admits every tool, then executes EXECUTE
   tools and durably suspends AWAIT_HUMAN tools until a person answers.
4. Finalizes each tool group via ``finalize_tool_group`` (writes the
   tool_result messages — the transcript invariant lives there).
5. With ``context_compaction``, compacts the model's context when a turn
   reports that its request would cross a limit, then runs that turn again.
   With ``CompactionConfig.background``, a turn past that lower mark starts a
   summary in a workflow of its own (``ContextSummaryWorkflow``), which outlives
   the run: it is stored at the next turn boundary after it is ready, by the
   summary's workflow when the thread has closed meanwhile. A run that ends never
   waits on one.
   This is unrelated to rotating Temporal's event history
   (``history_size_threshold``), which never changes what the model sees.

Activities report outcomes. Signals report external events. Only this workflow
advances the agent run. Deferred waits use ``workflow.wait_condition``: no
activity, worker thread, or polling loop remains active while a human decides.
"""

from __future__ import annotations

import asyncio
from datetime import timedelta
from dataclasses import replace
from temporalio import workflow
from temporalio.common import RetryPolicy
from temporalio.exceptions import (
    ActivityError,
    ApplicationError,
    CancelledError as TemporalCancelledError,
    ChildWorkflowError,
    WorkflowAlreadyStartedError,
    is_cancelled_exception,
)
from temporalio.workflow import ParentClosePolicy

with workflow.unsafe.imports_passed_through():
    from actant.runtime.temporal.activities import (
        RunActivities,
        ThreadActivities,
        ToolActivities,
    )

from actant.runtime.temporal.types import (
    AdmitDecision,
    AdmitInput,
    AdmitOutcome,
    ApplyThreadCancellationInput,
    ClaimInboxInput,
    CompactContextInput,
    CompactionConfig,
    CompactionTrigger,
    ContextSummary,
    DeferredToolResolution,
    ExecuteInput,
    ExecuteOutcome,
    ExecuteStatus,
    FinalizeRunInput,
    InboundMessage,
    ResolveToolInput,
    RunOutcome,
    RunTurnInput,
    StartRunInput,
    StoreSummaryInput,
    SummaryJob,
    ThreadInput,
    ThreadOutcome,
    ThreadStateView,
    ToolGroupInput,
    TurnResult,
)

#: Short store writes run as local activities. ``admit_tool`` does not: it runs application
#: code for up to ``_ADMIT_TIMEOUT``, which would hold the workflow task.
_ADMIT_TIMEOUT = timedelta(minutes=10)
_FINALIZE_TIMEOUT = timedelta(seconds=60)
_PROJECTION_TIMEOUT = timedelta(seconds=30)
#: A blocking compaction whose summary call failed tries again, backing off, within the
#: same run: a run that fails at once only has its caller start the next into the same
#: failure. A refusal that would end the same way again is non-retryable and fails at once.
#: A tool call whose worker was lost (it stopped heartbeating, or outlived its timeout)
#: is attempted again: ``execute_tool`` returns a stored result as is, runs a
#: ``retry_safe`` tool again, and closes any other as interrupted. Every failure inside
#: the activity is already a result, so only a lost attempt reaches this policy.
_LOST_TOOL_RETRY = RetryPolicy(maximum_attempts=3)
#: A model turn whose worker was lost is attempted again: ``run_turn`` picks up from what
#: the lost attempt stored, and fails every other error non-retryably.
_LOST_TURN_RETRY = RetryPolicy(maximum_attempts=3)
_VERIFY_WAKE = "actant-verify-carried-wake-v1"
_COMPACT_RETRY = RetryPolicy(
    initial_interval=timedelta(seconds=2), backoff_coefficient=2.0, maximum_attempts=3
)


class _StopSelected(Exception):
    """The worker observed a stop before its Temporal cancellation arrived."""


@workflow.defn
class AgentThreadWorkflow:
    """The thread.

    The workflow owns the durable lifetime of one agent thread. Each inbox
    activation starts an agent run that continues until ``COMPLETED``,
    ``EXHAUSTED``, ``FAILED``, or ``CANCELLED``. After finalization, the thread
    workflow closes if its inbox is empty. A later message starts a new
    execution with the same logical thread id and persisted transcript.

    Exhaustion ends only the current agent run. The agent thread remains alive
    and the next inbound message starts a fresh run with a fresh budget.
    """

    def __init__(self) -> None:
        self._inbox: list[InboundMessage] = []
        # The keys of the keyed messages this execution took, queued or already run.
        self._keys: set[str] = set()
        self._cancelled = False
        self._turn_count_total = 0
        self._run_number = 0
        self._handoff_required = False
        self._claim_interleaved = False
        self._closing = False
        self._driver: asyncio.Task | None = None
        self._current_run_id: str | None = None
        self._group_ids: set[str] = set()
        self._tool_resolutions: dict[str, DeferredToolResolution] = {}
        self._resolving_tool_ids: set[str] = set()
        self._resolved_tool_ids: set[str] = set()
        # Populated by ``run()`` so ``get_state`` can echo the workflow's
        # logical identity without parsing workflow_id strings.
        self._agent_id: str = ""
        self._thread_id: str = ""
        self._stop_reason: str | None = None
        # A background summary (``CompactionConfig.background``): the workflow this
        # execution started for it, and a summary sent to it that is not stored yet.
        self._summary_job: (
            workflow.ChildWorkflowHandle[ContextSummaryWorkflow, ContextSummary] | None
        ) = None
        self._summary_ready: ContextSummary | None = None
        self._last_run_id = ""

    # === Signals ===

    @workflow.signal
    def inbound(self, msg: InboundMessage) -> None:
        # Older signals rely on the workflow key. Durable hints need a store
        # check because the first signal with a given key may be obsolete.
        if msg.key is not None:
            if msg.key in self._keys and (msg.legacy or not workflow.patched(_VERIFY_WAKE)):
                return
            self._keys.add(msg.key)
        self._inbox.append(msg)

    @workflow.signal
    def cancel(self) -> None:
        self._cancelled = True

    @workflow.update
    def prepare_cancellation(self, run_id: str) -> bool:
        """Keep a pending cancellation RPC from following a logical successor."""
        if (self._current_run_id or self._last_run_id) != run_id:
            return False
        self._handoff_required = True
        return True

    @workflow.signal
    def cancel_run(self, run_id: str) -> None:
        """A worker that was offline can process the targeted signal on return."""
        if (self._current_run_id or self._last_run_id) != run_id:
            return
        self._handoff_required = True
        if not self._closing and self._driver is not None and not self._driver.cancelling():
            self._driver.cancel()

    @workflow.signal
    def resolve_tool(self, resolution: DeferredToolResolution) -> None:
        """Record the first resolution for a tool; duplicates are harmless."""
        tool_call_id = resolution.tool_call_id
        if tool_call_id not in self._group_ids and workflow.patched("actant-resolution-window-v1"):
            return
        if tool_call_id in self._resolving_tool_ids or tool_call_id in self._resolved_tool_ids:
            return
        self._tool_resolutions.setdefault(tool_call_id, resolution)

    @workflow.signal
    def summary_ready(self, summary: ContextSummary) -> None:
        """A background summary is written (``ContextSummaryWorkflow``)."""
        self._summary_ready = summary
        self._summary_job = None

    # === Queries ===

    @workflow.query
    def get_state(self) -> ThreadStateView:
        return ThreadStateView(
            agent_id=self._agent_id,
            thread_id=self._thread_id,
            inbox_size=len(self._inbox),
            turn_count_total=self._turn_count_total,
            current_run_id=self._current_run_id,
            cancelled=self._cancelled,
        )

    # === Run ===

    @workflow.run
    async def run(self, payload: ThreadInput) -> str:
        self._driver = asyncio.current_task()
        self._agent_id = payload.agent_id
        self._thread_id = payload.thread_id
        self._turn_count_total = payload.turn_count_total
        if (payload.carry_inbox or payload.carry_keys) and workflow.patched(
            "actant-carry-first-v2"
        ):
            self._restore_inbox(payload)
        else:
            self._inbox.extend(payload.carry_inbox)
            self._keys.update(payload.carry_keys)

        try:
            while True:
                await self._wait_for_message_or_cancellation()
                if self._cancelled:
                    break
                outcome = await self._run_next_agent_run(payload)
                if (not self._inbox or self._handoff_required) and self._summary_ready is not None:
                    await self._store_ready_summary(payload)
                if not self._inbox:
                    # Nothing left to do, so stop rather than sit open. The
                    # conversation is not over: history lives in the stores,
                    # and the next message starts this workflow again with
                    # the same id. Parking would only mean an idle execution
                    # per thread, held for as long as the thread exists.
                    return outcome.value
                # Only reached when messages arrived while the last run was
                # working, so the thread keeps going without ever going idle.
                # That is the one case where history still accumulates, and
                # the only reason rotation survives threads that end.
                self._rotate_history_if_needed(payload)
        except (
            _StopSelected,
            asyncio.CancelledError,
            TemporalCancelledError,
            ActivityError,
            ChildWorkflowError,
        ) as error:
            if isinstance(error, _StopSelected):
                self._handoff_required = True
            elif not isinstance(error, asyncio.CancelledError) and not _cancelled_activity(error):
                raise
            self._closing = True
            observed = isinstance(error, _StopSelected)
            if observed and workflow.patched("actant-cooperative-cleanup-v1"):
                # A late cancellation RPC may now catch this task anywhere
                # during cleanup. Join the original work before handing off.
                interrupted = await self._close_selected(payload)
            else:
                interrupted = False
                await self._record_cancellation(payload)
            if self._handoff_required and self._inbox:
                # Signals may arrive during finalization or the completion callback.
                # The receiver rechecks every durable request before claiming it.
                self._continue(payload)
            if observed and not interrupted:
                return ThreadOutcome.CANCELLED.value
            raise asyncio.CancelledError() from error
        return ThreadOutcome.CANCELLED.value

    async def _wait_for_message_or_cancellation(self) -> None:
        """Suspend the thread until a message arrives or it is cancelled."""
        await workflow.wait_condition(lambda: bool(self._inbox) or self._cancelled)

    async def _run_next_agent_run(self, payload: ThreadInput) -> ThreadOutcome:
        """Open, execute, and finalize one agent run for the queued inbox."""
        self._run_number += 1
        if workflow.patched("actant-execution-owner-v1"):
            # Keep the v1 public ID shape. The store records ownership separately.
            run_id = f"{workflow.info().run_id}.{self._run_number}"
        else:
            run_id = workflow.uuid4().hex
        self._current_run_id = self._last_run_id = run_id
        opening = len(self._inbox)

        # Seeded from the store because a thread ends when it is done
        # and restarts on the next message, so a count held only here would
        # reset and turn numbers would repeat within one thread.
        started = await workflow.execute_local_activity_method(
            RunActivities.start_run,
            StartRunInput(
                agent_id=payload.agent_id,
                thread_id=payload.thread_id,
                run_id=run_id,
                max_turns=payload.max_turns_per_run,
                parent_thread_id=payload.parent_thread_id,
                sandbox_id=payload.sandbox_id,
                sandbox_access=payload.sandbox_access,
                summarizer=(payload.context_compaction or CompactionConfig()).summarizer,
                opening=self._inbox[:opening]
                if any(not msg.legacy for msg in self._inbox[:opening])
                else None,
            ),
            start_to_close_timeout=_PROJECTION_TIMEOUT,
        )
        if started.conflict:
            raise ApplicationError(
                started.error or "run ownership conflict",
                type="RunOwnershipConflict",
                non_retryable=True,
            )
        new_messages = started.opening if started.opening is not None else self._inbox[:opening]
        self._inbox[:opening] = started.deferred
        if started.deferred:
            self._handoff_required = True
        if started.skipped:
            self._current_run_id = None
            return ThreadOutcome.CANCELLED if started.cancelled else ThreadOutcome.STOPPED
        self._turn_count_total = started.turn_count
        self._claim_interleaved = started.claim_interleaved
        payload = replace(payload, max_turns_per_run=started.max_turns)
        self._stop_reason = started.error
        outcome = (
            RunOutcome.FAILED
            if started.error is not None
            else await self._run_agent(payload, run_id, new_messages)
        )
        await self._finalize_run(payload, run_id, outcome, self._stop_reason)
        self._current_run_id = None
        return ThreadOutcome.STOPPED

    async def _finalize_run(
        self, payload: ThreadInput, run_id: str, outcome: RunOutcome, stop_reason: str | None
    ) -> None:
        """Close the run's projection, then tell the completion handler, if there is one."""
        finalized = FinalizeRunInput(
            agent_id=payload.agent_id,
            thread_id=payload.thread_id,
            run_id=run_id,
            outcome=outcome.value,
            turn_count=self._turn_count_total,
            stop_reason=stop_reason,
        )
        notify = await workflow.execute_local_activity_method(
            RunActivities.finalize_run, finalized, start_to_close_timeout=_PROJECTION_TIMEOUT
        )
        if notify:
            recoverable = workflow.patched("actant-completion-receipt-v2")
            try:
                await workflow.execute_activity_method(
                    RunActivities.notify_run_completed,
                    finalized,
                    start_to_close_timeout=timedelta(seconds=payload.activity_timeouts.tool_s),
                    retry_policy=RetryPolicy(maximum_attempts=3) if recoverable else None,
                )
            except ActivityError as error:
                if not recoverable or is_cancelled_exception(error):
                    raise
                workflow.logger.warning("actant.completion.pending run=%s", run_id)

    async def _run_agent(
        self,
        payload: ThreadInput,
        run_id: str,
        new_messages: list[InboundMessage],
    ) -> RunOutcome:
        """Run agent turns until a stop condition or the turn budget."""
        assert payload.max_turns_per_run is not None
        turns_remaining = payload.max_turns_per_run
        text_only_turns = 0

        while turns_remaining > 0 and not self._cancelled:
            if payload.interleave_inbox and self._inbox and not self._handoff_required:
                # Messages that arrived while the last turn's tools ran. The
                # previous group is finalized by now, so run_turn appends
                # them after its tool results and ahead of this model call.
                # Without the flag this branch is never taken, and a history
                # recorded before the flag existed replays unchanged.
                new_messages = [*new_messages, *await self._drain_inbox(run_id)]
            turn_id = workflow.uuid4().hex
            turn_index = self._turn_count_total + 1

            turn_input = RunTurnInput(
                agent_id=payload.agent_id,
                thread_id=payload.thread_id,
                run_id=run_id,
                turn_id=turn_id,
                turn_index=turn_index,
                new_messages=new_messages,
                text_only_turns=text_only_turns,
                run_turn_index=payload.max_turns_per_run - turns_remaining + 1,
                context_compaction=payload.context_compaction,
                summary=self._ready_summary(),
            )
            try:
                turn = await workflow.execute_activity_method(
                    RunActivities.run_turn,
                    turn_input,
                    start_to_close_timeout=timedelta(seconds=payload.activity_timeouts.turn_s),
                    heartbeat_timeout=timedelta(
                        seconds=payload.activity_timeouts.turn_heartbeat_s
                    ),
                    retry_policy=_LOST_TURN_RETRY,
                )
                if turn.compaction is not None and (
                    self._summary_job is not None or self._summary_ready is not None
                ):
                    # Past the hard limit with a summary already being written:
                    # wait for it rather than start another, store it, and
                    # measure the same turn again.
                    summary = await self._take_summary()
                    if summary is not None:
                        if payload.interleave_inbox and self._inbox and not self._handoff_required:
                            new_messages = [*new_messages, *await self._drain_inbox(run_id)]
                        turn_input = replace(
                            turn_input, new_messages=new_messages, summary=summary, admitted=True
                        )
                        turn = await workflow.execute_activity_method(
                            RunActivities.run_turn,
                            turn_input,
                            start_to_close_timeout=timedelta(
                                seconds=payload.activity_timeouts.turn_s
                            ),
                            heartbeat_timeout=timedelta(
                                seconds=payload.activity_timeouts.turn_heartbeat_s
                            ),
                            retry_policy=_LOST_TURN_RETRY,
                        )
                for _ in range(3):
                    if turn.compaction is None:
                        break
                    # The request would have crossed a context limit and
                    # nothing was sent. Decided by the activity alone: every
                    # history recorded without compaction has no such result
                    # and never reaches this branch.
                    stored = await workflow.execute_activity_method(
                        RunActivities.compact_context,
                        CompactContextInput(
                            agent_id=payload.agent_id,
                            thread_id=payload.thread_id,
                            run_id=run_id,
                            turn_id=turn_id,
                            turn_index=turn_index,
                            trigger=turn.compaction,
                            config=payload.context_compaction or CompactionConfig(),
                        ),
                        start_to_close_timeout=timedelta(
                            seconds=payload.activity_timeouts.compact_s
                        ),
                        retry_policy=_COMPACT_RETRY,
                    )
                    # A competing summary invalidates the old measurement.
                    # Recheck the enlarged request and current eligibility.
                    if payload.interleave_inbox and self._inbox and not self._handoff_required:
                        new_messages = [*new_messages, *await self._drain_inbox(run_id)]
                    turn = await workflow.execute_activity_method(
                        RunActivities.run_turn,
                        replace(
                            turn_input,
                            new_messages=new_messages,
                            compacted=stored is not None,
                            admitted=True,
                            summary=None,
                        ),
                        start_to_close_timeout=timedelta(seconds=payload.activity_timeouts.turn_s),
                        heartbeat_timeout=timedelta(
                            seconds=payload.activity_timeouts.turn_heartbeat_s
                        ),
                        retry_policy=_LOST_TURN_RETRY,
                    )
                if turn.compaction is not None:
                    raise RuntimeError("context kept changing during compaction")
            except Exception as error:
                if _cancelled_activity(error):
                    raise
                self._stop_reason = str(error.__cause__ or error)
                # An ordinary turn failure leaves the thread available.
                return RunOutcome.FAILED

            if turn.unconsumed:
                # The committed turn did not see these signals. They were already
                # accepted by inbound(), so preserve their order and dedup keys.
                self._inbox[:0] = new_messages[-turn.unconsumed :]
            new_messages = []
            if turn.cancelled:
                raise _StopSelected
            if turn.held:
                self._stop_reason = turn.stop_reason
                return RunOutcome.EXHAUSTED
            self._turn_count_total += 1
            turns_remaining -= 1
            if turn.summarize is not None:
                # Only a thread with ``CompactionConfig.background`` reports this.
                await self._start_summary(payload, run_id, turn_id, turn_index, turn.summarize)

            if not turn.tool_calls:
                if turn.reminded:
                    # A task agent answered in prose; the activity appended the
                    # reminder, so the next turn sees it.
                    text_only_turns += 1
                    continue
                if turn.stop_reason is not None:
                    self._stop_reason = turn.stop_reason
                    return RunOutcome.EXHAUSTED
                return RunOutcome.COMPLETED

            try:
                should_stop = await self._run_tool_group(payload, turn)
            except ApplicationError:
                # A local group's exhausted write can surface directly, with no
                # ActivityError wrapper. Older histories ended the workflow here.
                if not workflow.patched("actant-repair-group-failure-v1"):
                    raise
                self._stop_reason = "Tool result publication failed"
                return RunOutcome.FAILED
            except ActivityError as error:
                if _cancelled_activity(error):
                    raise
                self._stop_reason = str(error.__cause__ or error)
                return RunOutcome.FAILED
            if self._cancelled:
                return RunOutcome.CANCELLED
            if should_stop:
                return RunOutcome.COMPLETED

        if self._cancelled:
            return RunOutcome.CANCELLED
        return RunOutcome.EXHAUSTED

    async def _run_tool_group(
        self,
        payload: ThreadInput,
        turn: TurnResult,
    ) -> bool:
        # A caller may respond as soon as admission persists a prompt, while
        # its activity result is still in flight. Never carry answers forward
        # to a group that hasn't even begun admission.
        self._group_ids = {call.id for call in turn.tool_calls}
        try:
            return await self._process_group(payload, turn)
        finally:
            for key in self._group_ids:
                self._tool_resolutions.pop(key, None)
            self._group_ids.clear()

    async def _process_group(self, payload: ThreadInput, turn: TurnResult) -> bool:
        """Admit, execute or resolve in parallel, then finalize once.

        Tool exceptions become structured results. A tool call lost with its
        worker is attempted again (``_LOST_TOOL_RETRY``) and ends as a result too.
        Other Temporal-level failures fail the run after siblings drain.
        Every tool_call ends with a terminal status and a persisted
        result by the time ``finalize_tool_group`` runs — which appends
        the tool_result messages and closes the transcript invariant.
        """
        run_id = turn.tool_calls[0].run_id
        group_id = turn.tool_calls[0].group_id

        # A policy hook and a human approval can each execute application code.
        decision_heartbeat = (
            timedelta(seconds=payload.activity_timeouts.tool_heartbeat_s)
            if workflow.patched("actant-decision-heartbeats-v1")
            else None
        )
        # 1. Classify all tools in parallel.
        admit_handles = [
            workflow.start_activity_method(
                ToolActivities.admit_tool,
                AdmitInput(
                    agent_id=payload.agent_id,
                    thread_id=payload.thread_id,
                    run_id=run_id,
                    tool_call_id=spec.id,
                ),
                start_to_close_timeout=_ADMIT_TIMEOUT,
                heartbeat_timeout=decision_heartbeat,
                retry_policy=RetryPolicy(maximum_attempts=1),
            )
            for spec in turn.tool_calls
        ]
        admits: dict[str, AdmitOutcome] = {}
        admission_error: ActivityError | None = None
        for fut in workflow.as_completed(admit_handles):
            try:
                outcome = await fut
                admits[outcome.tool_call_id] = outcome
            except ActivityError as error:
                admission_error = error
        if any(a.cancelled for a in admits.values()):
            raise _StopSelected
        if admission_error is not None:
            raise admission_error

        # 2. Each tool produces one outcome. EXECUTE runs it. AWAIT_HUMAN
        #    suspends inside the workflow until a person answers. DENY is
        #    already terminal -- admission wrote the refusal as its result.
        exec_handles = []
        for spec in turn.tool_calls:
            decision = admits[spec.id].decision
            if decision == AdmitDecision.EXECUTE.value:
                exec_handles.append(
                    workflow.start_activity_method(
                        ToolActivities.execute_tool,
                        ExecuteInput(
                            agent_id=payload.agent_id,
                            thread_id=payload.thread_id,
                            run_id=run_id,
                            tool_call_id=spec.id,
                            context=payload.context,
                        ),
                        start_to_close_timeout=timedelta(seconds=payload.activity_timeouts.tool_s),
                        # The activity heartbeats while a tool runs, so a
                        # worker that dies mid-tool is noticed in minutes
                        # rather than at the tool's ceiling.
                        heartbeat_timeout=timedelta(
                            seconds=payload.activity_timeouts.tool_heartbeat_s
                        ),
                        retry_policy=_LOST_TOOL_RETRY,
                    )
                )
            elif decision == AdmitDecision.AWAIT_HUMAN.value:
                exec_handles.append(
                    asyncio.create_task(
                        self._resolve_tool(
                            payload,
                            heartbeat_timeout=decision_heartbeat,
                            run_id=run_id,
                            tool_call_id=spec.id,
                        )
                    )
                )
            # else DENY -- admission already produced the result, so there
            # is nothing to wait on and nothing to run.

        # 3. This is the durable tool-group barrier. Temporal wakes the
        #    workflow only for activity completions, signals, timers, or cancel.
        terminal_tool = False
        execution_error: ActivityError | None = None
        for fut in workflow.as_completed(exec_handles):
            try:
                outcome = await fut  # result already persisted by activity body
                terminal_tool = terminal_tool or outcome.terminal
            except ActivityError as error:
                # Drain siblings before finalization; do not race late tool writes.
                # Reached only once its retries are spent.
                execution_error = error
        if execution_error is not None:
            raise execution_error

        if self._cancelled:
            return terminal_tool

        # 4. Finalize the group — appends tool_result messages in
        #    sorted-by-id order, closing the transcript invariant.
        selected = await workflow.execute_local_activity_method(
            ToolActivities.finalize_tool_group,
            ToolGroupInput.for_turn(payload, turn)
            if workflow.patched("actant-scoped-tool-groups-v1")
            else group_id,
            start_to_close_timeout=_FINALIZE_TIMEOUT,
            retry_policy=RetryPolicy(maximum_attempts=2),
        )
        if selected:
            raise _StopSelected
        return terminal_tool

    async def _resolve_tool(
        self,
        payload: ThreadInput,
        *,
        run_id: str,
        tool_call_id: str,
        heartbeat_timeout: timedelta | None,
    ) -> ExecuteOutcome:
        """Suspend until one external resolution arrives, then persist it."""
        try:
            await workflow.wait_condition(
                lambda: tool_call_id in self._tool_resolutions or self._cancelled,
                timeout=timedelta(seconds=payload.external_resolution_timeout_seconds),
                timeout_summary=f"resolve-tool-{tool_call_id}",
            )
        except asyncio.TimeoutError:
            resolution = None
        else:
            if self._cancelled:
                return ExecuteOutcome(
                    tool_call_id=tool_call_id,
                    status=ExecuteStatus.FAILED.value,
                )
            resolution = self._tool_resolutions.pop(tool_call_id)
            self._resolving_tool_ids.add(tool_call_id)

        outcome = await workflow.execute_activity_method(
            ToolActivities.resolve_tool,
            ResolveToolInput(
                agent_id=payload.agent_id,
                thread_id=payload.thread_id,
                run_id=run_id,
                tool_call_id=tool_call_id,
                resolution=resolution,
            ),
            heartbeat_timeout=heartbeat_timeout,
            start_to_close_timeout=timedelta(seconds=payload.activity_timeouts.tool_s),
            retry_policy=RetryPolicy(maximum_attempts=1),
        )
        self._resolving_tool_ids.discard(tool_call_id)
        self._resolved_tool_ids.add(tool_call_id)
        return outcome

    async def _close_selected(self, payload: ThreadInput) -> bool:
        """Commit cancellation and cleanup before the final local handoff."""

        async def close() -> None:
            # This activity commits the cancellation, including notification
            # intent. Do not make a new poller pick it up after the finalizer.
            await self._apply_cancellation(payload)
            if self._current_run_id is not None:
                await self._finalize_run(payload, self._current_run_id, RunOutcome.CANCELLED, None)

        task = asyncio.create_task(close())
        interrupted = False
        while not task.done():
            try:
                await asyncio.shield(task)
            except asyncio.CancelledError:
                interrupted = True
        task.result()
        return interrupted

    async def _record_cancellation(self, payload: ThreadInput) -> None:
        """Persist cancellation without leaving an open run or tool call."""
        if self._current_run_id is not None:
            await asyncio.shield(
                self._finalize_run(payload, self._current_run_id, RunOutcome.CANCELLED, None)
            )
        await asyncio.shield(self._apply_cancellation(payload))

    async def _apply_cancellation(self, payload: ThreadInput) -> None:
        await workflow.execute_activity_method(
            ThreadActivities.apply_thread_cancellation,
            ApplyThreadCancellationInput(
                agent_id=payload.agent_id,
                thread_id=payload.thread_id,
                run_id=self._current_run_id or self._last_run_id or None,
            ),
            start_to_close_timeout=_PROJECTION_TIMEOUT,
        )

    async def _start_summary(
        self,
        payload: ThreadInput,
        run_id: str,
        turn_id: str,
        turn_index: int,
        trigger: CompactionTrigger,
    ) -> None:
        """Start the background summary's workflow, unless one is in flight or ready. One
        an earlier execution of this thread started is found by its id."""
        if self._summary_job is not None or self._summary_ready is not None:
            return
        job = SummaryJob(
            CompactContextInput(
                agent_id=payload.agent_id,
                thread_id=payload.thread_id,
                run_id=run_id,
                turn_id=turn_id,
                turn_index=turn_index,
                trigger=trigger,
                config=payload.context_compaction or CompactionConfig(),
            ),
            compact_s=payload.activity_timeouts.compact_s,
        )
        try:
            self._summary_job = await workflow.start_child_workflow(
                ContextSummaryWorkflow.run,
                job,
                id=f"{workflow.info().workflow_id}-summary",
                parent_close_policy=ParentClosePolicy.ABANDON,
            )
        except WorkflowAlreadyStartedError:
            pass  # an earlier execution's, still being written: it lands on its own

    async def _store_ready_summary(self, payload: ThreadInput) -> None:
        """Store a summary that arrived after this execution's last turn."""
        summary, self._summary_ready = self._summary_ready, None
        assert summary is not None
        config = payload.context_compaction or CompactionConfig()
        await _store(
            StoreSummaryInput(self._agent_id, self._thread_id, self._last_run_id, summary, config)
        )

    def _ready_summary(self) -> ContextSummary | None:
        """The background summary, when it is ready; never waits for one."""
        ready, self._summary_ready = self._summary_ready, None
        return ready

    async def _take_summary(self) -> ContextSummary | None:
        """Wait for the background summary. A failed one changed nothing: the
        hard limit still compacts when it is reached."""
        job, self._summary_job = self._summary_job, None
        if self._summary_ready is None and job is not None:
            try:
                self._summary_ready = await job
            except ChildWorkflowError as error:
                if _cancelled_activity(error):
                    raise
                workflow.logger.warning(
                    "actant.compaction.background_failed thread=%s error=%s",
                    self._thread_id,
                    type(error.__cause__ or error).__name__,
                )
        return self._ready_summary()

    def _restore_inbox(self, payload: ThreadInput) -> None:
        """Temporal may run signals queued on the first task before the run method."""
        received = self._inbox
        self._inbox = list(payload.carry_inbox)
        carried = {m.key: i for i, m in enumerate(self._inbox) if m.key is not None}
        self._keys = set(payload.carry_keys).union(carried)
        for message in received:
            if message.key is not None and message.key in carried:
                if not message.legacy and workflow.patched(_VERIFY_WAKE):
                    # Preserve both candidates until the receiver can verify the
                    # request. A matching retry keeps its slot in the old prefix.
                    self._inbox.append(message)
                    continue
                index = carried[message.key]
                previous = self._inbox[index]
                if (
                    previous.legacy
                    and message.request_id is not None
                    and previous == replace(message, request_id=None, position=None)
                ):
                    # A durable retry can supply the identity of a carried legacy message.
                    self._inbox[index] = message
            else:
                self.inbound(message)

    def _rotate_history_if_needed(self, payload: ThreadInput) -> None:
        """Rotate Temporal's event history between agent runs, preserving thread state.

        Not model-context compaction: the model's request is built from the
        stores, so rotating never changes what the model sees.
        """
        if not self._handoff_required:
            if workflow.info().get_current_history_length() <= _history_rotation_threshold(
                payload
            ):
                return
            if self._summary_ready is not None:
                return  # soft: store the summary sent to this execution before rotation
        self._continue(payload)

    def _continue(self, payload: ThreadInput) -> None:
        """Carry a deferred batch to a fresh execution before opening another run."""
        workflow.continue_as_new(
            replace(
                payload,
                carry_inbox=list(self._inbox),
                carry_keys=sorted(self._keys),
                turn_count_total=self._turn_count_total,
            )
        )

    async def _drain_inbox(self, run_id: str) -> list[InboundMessage]:
        msgs = list(self._inbox)
        batch = msgs
        if self._claim_interleaved or any(not m.legacy for m in msgs):
            batch = await workflow.execute_local_activity_method(
                ThreadActivities.claim_inbox,
                ClaimInboxInput(
                    self._agent_id, self._thread_id, run_id, workflow.uuid4().hex, msgs
                ),
                start_to_close_timeout=_PROJECTION_TIMEOUT,
            )
            if batch is None:
                # A stop selected this run or the batch has a different parent.
                # Keep even legacy signals in the workflow for the handoff.
                self._handoff_required = True
                return []
        del self._inbox[: len(msgs)]
        return batch


def _cancelled_activity(error: BaseException) -> bool:
    """A child can be cancelled independently while its parent still needs the turn."""
    if not is_cancelled_exception(error) or not workflow.patched(
        "actant-activity-cancellation-v1"
    ):
        return False
    if not workflow.patched("actant-cancellation-origin-v2"):
        return True
    task = asyncio.current_task()
    return task is not None and task.cancelling() > 0


def _history_rotation_threshold(payload: ThreadInput) -> int:
    return max(1, payload.history_size_threshold)


@workflow.defn
class ContextSummaryWorkflow:
    """A background summary (``CompactionConfig.background``), written beside a thread's
    turns and outliving its run, so no run ends waiting on one. Sent to the thread to
    store at its next turn boundary; stored here when the thread has closed meanwhile,
    since no turn is open then. One stale by then (compacted since) is dropped."""

    @workflow.run
    async def run(self, job: SummaryJob) -> ContextSummary:
        summary = await workflow.execute_activity_method(
            RunActivities.summarize_context,
            job.compact,
            start_to_close_timeout=timedelta(seconds=job.compact_s),
            retry_policy=RetryPolicy(maximum_attempts=1),
        )
        parent = workflow.info().parent
        assert parent is not None
        try:
            # by id, not run: a later execution of the thread takes it as well
            thread = workflow.get_external_workflow_handle(parent.workflow_id)
            await thread.signal(AgentThreadWorkflow.summary_ready, summary)
        except ApplicationError:  # the thread has closed
            c = job.compact
            await _store(StoreSummaryInput(c.agent_id, c.thread_id, c.run_id, summary, c.config))
        return summary


async def _store(store: StoreSummaryInput) -> None:
    try:
        await workflow.execute_activity_method(
            RunActivities.store_summary,
            store,
            start_to_close_timeout=_PROJECTION_TIMEOUT,
            retry_policy=RetryPolicy(maximum_attempts=1),
        )
    except ActivityError as error:
        if _cancelled_activity(error):
            raise
        workflow.logger.warning(
            "actant.compaction.store_failed error=%s", type(error.__cause__ or error).__name__
        )


# Convenience name so callers don't have to know the class location for
# Worker registration.
WORKFLOWS: list[type] = [AgentThreadWorkflow, ContextSummaryWorkflow]
