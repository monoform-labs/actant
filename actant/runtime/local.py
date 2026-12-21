"""Run a thread in this process, over the same activities the workflow runs.

`AgentRuntime` hosts a Temporal workflow that drives `RunActivities` and `ToolActivities`
through `execute_activity`. Durability is what that buys, and it costs a server, a worker and
a task queue. A laptop that wants one agent to finish one job needs none of that, and before
this the only way to have it was a second agent loop, which then drifts from the first.

So this is a second *caller*, not a second loop: the same `start_run`, `run_turn` and
`finalize_run`, branching on the same `TurnResult` fields, with `await` where the workflow
has `execute_activity`. What it gives up is exactly what Temporal was providing: nothing
survives the process, a tool requiring human approval is blocked, and a crash is a
traceback rather than a replayable history.

    stores = InMemoryRuntimeStores()
    runtime = LocalThreadRuntime(ActivityContext(stores=stores, resolve_agent=...))
    outcome = await runtime.run(ThreadInput(agent_id=..., thread_id=...), messages)
"""

from __future__ import annotations

import asyncio
import logging
import uuid
from collections.abc import Awaitable, Iterable
from dataclasses import replace
from typing import TypeVar

import actant.runtime.resources as resources
import actant.runtime.stops as stops
from actant.runtime.completion import RunCompletion
from actant.runtime.interfaces.receipts import Due
from actant.runtime.notifications import verified_completion
from actant.runtime.temporal.generations import generation
from actant.runtime.temporal.ownership import owns_execution, worker_owns_run

from actant.runtime.temporal.activities.runs import RunActivities
from actant.runtime.temporal.activities.tools import ToolActivities
from actant.runtime.temporal.binding import local_driver
from actant.runtime.temporal.types import (
    AdmitDecision,
    AdmitInput,
    ApplyThreadCancellationInput,
    CompactContextInput,
    CompactionConfig,
    ContextSummary,
    ExecuteInput,
    FinalizeRunInput,
    InboundMessage,
    RunOutcome,
    RunTurnInput,
    StartRunInput,
    StoreSummaryInput,
    ThreadInput,
    ToolGroupInput,
    TurnResult,
)

__all__ = ["LocalRun", "LocalThreadRuntime"]

logger = logging.getLogger(__name__)


_T = TypeVar("_T")


async def _drain(activities: Iterable[Awaitable[_T]]) -> list[_T]:
    """A failed sibling must not race group repair or its provider's cleanup."""
    results = await asyncio.gather(*activities, return_exceptions=True)
    completed = []
    for result in results:
        if isinstance(result, BaseException):
            raise result
        completed.append(result)
    return completed


class LocalRun:
    """One run's outcome, stop reason and last committed thread turn count."""

    def __init__(self, outcome: RunOutcome, turn_count: int, stop_reason: str | None) -> None:
        self.outcome = outcome
        self.turn_count = turn_count
        self.stop_reason = stop_reason

    def __repr__(self) -> str:
        return (
            f"LocalRun({self.outcome.value}, turns={self.turn_count}, "
            f"stop_reason={self.stop_reason!r})"
        )


class LocalThreadRuntime:
    """The workflow's turn loop, in this process.

    When called inside a Temporal activity, each local run still has a fresh
    identity. A retry of that hosting activity can only use `retry_safe` tools.
    Its earlier delivery may have finished the same operation in another run.
    """

    def __init__(self, context) -> None:
        self._runs = RunActivities(context)
        self._tools = ToolActivities(context)
        # A background summary in flight per (agent, thread), as the workflow keeps one,
        # and the threads with a run open (a summary written while none is stores itself).
        self._summarizing: dict[tuple[str, str], asyncio.Task[ContextSummary | None]] = {}
        self._running: dict[tuple[str, str], str] = {}

    async def retry_completion(self, agent_id: str, thread_id: str, run_id: str) -> bool:
        """Redeliver an unacknowledged local callback after its run has closed."""
        with local_driver():
            return await self._runs.deliver_completion(agent_id, thread_id, run_id, scope="")

    async def retry_release(self, agent_id: str, thread_id: str, run_id: str) -> bool:
        """Retry only a release requested by an interrupted local run."""
        ctx = self._runs.context
        with local_driver():
            return await resources.retire(
                ctx.stores, ctx.sandboxes, Due(agent_id, thread_id, run_id), scope=""
            )

    async def run(
        self,
        payload: ThreadInput,
        messages: list[InboundMessage] | None = None,
    ) -> LocalRun:
        """Turns until the agent stops, its budget runs out, or a terminal tool ends it."""

        with local_driver():
            return await self._drive(payload, messages)

    async def _drive(
        self, payload: ThreadInput, messages: list[InboundMessage] | None
    ) -> LocalRun:
        key = self._key(payload)
        run_id = uuid.uuid4().hex
        try:
            return await self._run(payload, messages, run_id)
        except asyncio.CancelledError:
            try:
                await self._cancel_run(self._key(payload), run_id)
            except Exception as error:
                # Preserve cancellation without logging an application payload.
                logger.warning(
                    "actant.local.cancellation_failed run=%s error=%s",
                    run_id,
                    type(error).__name__,
                )
            raise
        finally:
            # A completion callback can already be running the successor.
            if self._running.get(key) == run_id:
                del self._running[key]

    async def _cancel_run(self, key: tuple[str, str], run_id: str) -> None:
        """Join the durable close and release even during repeated shutdown."""
        task = asyncio.create_task(self._close_cancelled(key, run_id))
        interrupted = None
        while not task.done():
            try:
                await asyncio.shield(task)
            except asyncio.CancelledError as error:
                interrupted = error
        # Host delivery remains interruptible. A cancelled claim is retryable.
        if event := task.result():
            await self._cancel_descendants(event)
            await self._deliver(event)
        if interrupted:
            raise interrupted

    async def _deliver(self, event: RunCompletion) -> None:
        if self._runs.context.run_completion_handler is None:
            await self._runs.observe_completion(event)
        else:
            await self.retry_completion(event.agent_id, event.thread_id, event.run_id)

    async def _cancel_descendants(self, event: RunCompletion) -> None:
        """Only a target-aware hook can acknowledge the cancelled owner's subtree."""
        ctx = self._runs.context
        if ctx.cancel_descendants is None:
            return
        target = ApplyThreadCancellationInput(event.agent_id, event.thread_id, event.run_id)
        try:
            done = await ctx.cancel_descendants(target)
        except Exception as error:
            logger.warning(
                "actant.local.descendants_failed run=%s error=%s",
                event.run_id,
                type(error).__name__,
            )
            done = False
        async with ctx.stores.thread_transaction(event.agent_id, event.thread_id) as tx:
            await stops.acknowledge(tx, event.run_id, descendants=done is True)

    async def _close_cancelled(self, key: tuple[str, str], run_id: str) -> RunCompletion | None:
        """A cancelled task has no workflow finalizer to release its owner."""
        agent, thread = key
        stores = self._runs.context.stores
        async with stores.thread_transaction(agent, thread) as tx:
            owner = await generation(tx, run_id)
            if owner is None or not owns_execution(owner):
                return None  # start_run never committed here.
            row = await tx.receipts.get("completion", run_id)
            if row is None:
                subject = await tx.threads.get(agent, thread)
                if subject.active_run_id != run_id or not await worker_owns_run(tx, run_id):
                    return None
            elif await tx.receipts.get("worker_cleanup", run_id):
                return None  # Interrupted after cleanup, e.g. inside delivery.
        if row is None:
            await self._runs.close_run(
                FinalizeRunInput(
                    agent, thread, run_id, RunOutcome.CANCELLED.value, owner.started.turn_count
                ),
                emit=False,
            )
        async with stores.thread_transaction(agent, thread) as tx:
            row = await tx.receipts.get("completion", run_id)
            event = verified_completion(tx, row, owner) if row else None
            if row is None or event is None or event.outcome != RunOutcome.CANCELLED:
                return None  # Success or failure won the race.

        summary = self._summarizing.pop(key, None) if self._running.get(key) == run_id else None
        if summary is not None:
            summary.cancel()
            await asyncio.gather(summary, return_exceptions=True)
        async with stores.thread_transaction(agent, thread) as tx:
            if owner != await generation(tx, run_id):
                return None
            released = await resources.reached_cleanup(tx, run_id)
            if released:
                await stops.acknowledge(tx, run_id, cleanup=True)
        if not released:
            await self.retry_release(agent, thread, run_id)
        return event

    async def _run(
        self, payload: ThreadInput, messages: list[InboundMessage] | None, run_id: str
    ) -> LocalRun:
        started = await self._runs.start_run(
            StartRunInput(
                agent_id=payload.agent_id,
                thread_id=payload.thread_id,
                run_id=run_id,
                max_turns=payload.max_turns_per_run,
                parent_thread_id=payload.parent_thread_id,
                sandbox_id=payload.sandbox_id,
                sandbox_access=payload.sandbox_access,
                summarizer=(payload.context_compaction or CompactionConfig()).summarizer,
            )
        )
        if started.conflict:
            return LocalRun(RunOutcome.FAILED, started.turn_count, started.error)
        # The transaction in start_run is the ownership check across instances.
        # This map only routes this process's background summaries.
        self._running[self._key(payload)] = run_id
        if started.error is not None:  # an invalid definition: a terminal run, not a loop
            return await self._finalize_run(
                FinalizeRunInput(
                    agent_id=payload.agent_id,
                    thread_id=payload.thread_id,
                    run_id=run_id,
                    outcome=RunOutcome.FAILED.value,
                    turn_count=started.turn_count,
                    stop_reason=started.error,
                )
            )
        turns_remaining = started.max_turns
        turn_count = started.turn_count
        new_messages = list(messages or [])
        text_only_turns = 0
        stop_reason: str | None = None
        outcome = RunOutcome.EXHAUSTED

        while turns_remaining > 0:
            turn_input = RunTurnInput(
                agent_id=payload.agent_id,
                thread_id=payload.thread_id,
                run_id=run_id,
                turn_id=uuid.uuid4().hex,
                turn_index=turn_count + 1,
                new_messages=new_messages,
                text_only_turns=text_only_turns,
                run_turn_index=started.max_turns - turns_remaining + 1,
                context_compaction=payload.context_compaction,
                summary=await self._ready_summary(payload),
            )
            try:
                turn = await self._runs.run_turn(turn_input)
                if turn.compaction is not None and self._key(payload) in self._summarizing:
                    # wait for the summary being written, store it, measure again
                    summary = await self._take_summary(payload)
                    if summary is not None:
                        turn_input = replace(turn_input, summary=summary, admitted=True)
                        turn = await self._runs.run_turn(turn_input)
                for _ in range(3):
                    if turn.compaction is None:
                        break
                    stored = await self._runs.compact_context(
                        CompactContextInput(
                            agent_id=payload.agent_id,
                            thread_id=payload.thread_id,
                            run_id=run_id,
                            turn_id=turn_input.turn_id,
                            turn_index=turn_input.turn_index,
                            trigger=turn.compaction,
                            config=payload.context_compaction or CompactionConfig(),
                        )
                    )
                    turn = await self._runs.run_turn(
                        replace(
                            turn_input, compacted=stored is not None, admitted=True, summary=None
                        )
                    )
                if turn.compaction is not None:
                    raise RuntimeError("context kept changing during compaction")
            except Exception as error:  # the workflow fails the run here too
                stop_reason = str(error.__cause__ or error)
                outcome = RunOutcome.FAILED
                break

            new_messages = []
            if turn.cancelled:
                await self._cancel_run(self._key(payload), run_id)
                return LocalRun(RunOutcome.CANCELLED, turn_count, None)
            if turn.held:
                stop_reason, outcome = turn.stop_reason, RunOutcome.EXHAUSTED
                break
            turn_count = turn.turn_index
            turns_remaining -= 1
            if turn.summarize is not None and self._key(payload) not in self._summarizing:
                self._summarizing[self._key(payload)] = asyncio.create_task(
                    self._summarize(
                        payload,
                        CompactContextInput(
                            agent_id=payload.agent_id,
                            thread_id=payload.thread_id,
                            run_id=run_id,
                            turn_id=turn_input.turn_id,
                            turn_index=turn_count,
                            trigger=turn.summarize,
                            config=payload.context_compaction or CompactionConfig(),
                        ),
                    )
                )

            if not turn.tool_calls:
                if turn.reminded:  # answered in prose; the reminder is already appended
                    text_only_turns += 1
                    continue
                if turn.stop_reason is not None:
                    stop_reason, outcome = turn.stop_reason, RunOutcome.EXHAUSTED
                else:
                    outcome = RunOutcome.COMPLETED
                break

            try:
                group_outcome = await self._run_tool_group(payload, turn)
            except Exception as error:
                stop_reason = str(error.__cause__ or error)
                outcome = RunOutcome.FAILED
                break
            if group_outcome is not None:
                outcome = group_outcome
                break

        result = await self._finalize_run(
            FinalizeRunInput(
                agent_id=payload.agent_id,
                thread_id=payload.thread_id,
                run_id=run_id,
                outcome=outcome.value,
                turn_count=turn_count,
                stop_reason=stop_reason,
            )
        )
        # A summary ready by now is stored; one still being written stores itself.
        if (
            self._running.get(self._key(payload)) == run_id
            and (summary := await self._ready_summary(payload)) is not None
        ):
            await self._store(payload, run_id, summary)
        return result

    @staticmethod
    def _key(payload: ThreadInput) -> tuple[str, str]:
        return payload.agent_id, payload.thread_id

    async def _finalize_run(self, finalized: FinalizeRunInput) -> LocalRun:
        """Cancellation may have closed this run before the model returned."""
        await self._runs.close_run(finalized, emit=False)
        agent, thread, run_id = finalized.agent_id, finalized.thread_id, finalized.run_id
        async with self._runs.context.stores.thread_transaction(agent, thread) as tx:
            owner = await generation(tx, run_id)
            row = await tx.receipts.get("completion", run_id)
            event = verified_completion(tx, row, owner) if row else None
            if owner is None or not owns_execution(owner) or event is None or row is None:
                raise RuntimeError("no verified completion for the local run")
            charge = await tx.receipts.get("budget", run_id)
            turn_count = owner.started.turn_count + (charge.position if charge else 0)
        if event.outcome == RunOutcome.CANCELLED:
            await self._cancel_run((agent, thread), run_id)
        else:
            await self._deliver(event)
        return LocalRun(RunOutcome(event.outcome), turn_count, event.stop_reason)

    async def _ready_summary(self, payload: ThreadInput) -> ContextSummary | None:
        task = self._summarizing.get(self._key(payload))
        if task is None or not task.done():
            return None
        return await self._take_summary(payload)

    async def _take_summary(self, payload: ThreadInput) -> ContextSummary | None:
        task = self._summarizing.pop(self._key(payload), None)
        if task is None:
            return None
        try:
            return await task
        except asyncio.CancelledError:
            parent = asyncio.current_task()
            if parent is None or parent.cancelling():
                raise
            # Only this optional task was cancelled, possibly before this run.
            return None

    async def _summarize(
        self, payload: ThreadInput, compact: CompactContextInput
    ) -> ContextSummary | None:
        """The background summary, beside the turns. Taken at the next turn boundary;
        stored here when the thread has no run open by then, so no run waits on it."""
        key = self._key(payload)
        try:
            summary = await self._runs.summarize_context(compact)
        except Exception as error:
            self._summary_failed(payload, error)
            return None
        finally:
            idle = (
                key not in self._running and self._summarizing.get(key) is asyncio.current_task()
            )
            if idle:
                del self._summarizing[key]
        if idle:
            await self._store(payload, compact.run_id, summary)
        return summary

    @staticmethod
    def _summary_failed(payload: ThreadInput, error: Exception) -> None:
        logger.warning(
            "actant.compaction.background_failed thread=%s error=%s",
            payload.thread_id,
            type(error.__cause__ or error).__name__,
        )

    async def _store(self, payload: ThreadInput, run_id: str, summary: ContextSummary) -> None:
        """The hard limit can compact again if this optional write fails."""
        try:
            await self._runs.store_summary(
                StoreSummaryInput(
                    agent_id=payload.agent_id,
                    thread_id=payload.thread_id,
                    run_id=run_id,
                    summary=summary,
                    config=payload.context_compaction or CompactionConfig(),
                )
            )
        except Exception as error:
            self._summary_failed(payload, error)

    async def _run_tool_group(self, payload: ThreadInput, turn: TurnResult) -> RunOutcome | None:
        """Admit every call, run what may run, then finalize the group once.

        A local call cannot be resumed by an external approval. Deny the request
        during admission so there is never a suspended tool after the run ends.
        """

        run_id = turn.tool_calls[0].run_id

        admits = await _drain(
            self._tools.admit_tool(
                AdmitInput(
                    agent_id=payload.agent_id,
                    thread_id=payload.thread_id,
                    run_id=run_id,
                    tool_call_id=spec.id,
                    allow_wait=False,
                )
            )
            for spec in turn.tool_calls
        )
        if any(a.cancelled for a in admits):
            return RunOutcome.CANCELLED
        decisions = {a.tool_call_id: a.decision for a in admits}

        running = [
            self._tools.execute_tool(
                ExecuteInput(
                    agent_id=payload.agent_id,
                    thread_id=payload.thread_id,
                    run_id=run_id,
                    tool_call_id=spec.id,
                    context=payload.context,
                )
            )
            for spec in turn.tool_calls
            if decisions.get(spec.id) == AdmitDecision.EXECUTE.value
        ]
        outcomes = await _drain(running)
        terminal = any(outcome.terminal for outcome in outcomes)
        if await self._tools.finalize_tool_group(ToolGroupInput.for_turn(payload, turn)):
            return RunOutcome.CANCELLED
        return RunOutcome.COMPLETED if terminal else None
