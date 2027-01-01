"""Activities that open, advance, and finalize agent runs."""

from __future__ import annotations

import asyncio
import logging
import time
from dataclasses import dataclass, replace
from typing import cast

from temporalio import activity
from temporalio.exceptions import ApplicationError

from actant.runtime.types.threads import RunOutcome
from actant.agents import AgentDefinition
from actant.infra.blocks import Block
from actant.llm.arguments import parse_arguments
from actant.core import new_id
from actant.infra.temporal import heartbeating
from actant.llm.errors import StreamCancelled
from actant.llm.messages import Message, ToolCall as LLMToolCall
from actant.runtime.compaction import (
    build_view,
)
from actant.runtime.events.runtime import RuntimeEvents
from actant.runtime.completion import RunCompletion
from actant.runtime.gate import TurnStart
from actant.runtime.subagents import report
from actant.runtime.temporal.activities.compaction import (
    CompactionActivities,
    compaction_trigger,
    image_cap,
)
from actant.runtime.temporal.activities.context import ActivityContext
from actant.runtime.temporal.types import (
    ThreadRef,
    ActivityName,
    CompactionTrigger,
    ContextSummary,
    FinalizedRun,
    FinalizeRunInput,
    OpenedThread,
    RunTurnInput,
    StartRunInput,
    StartedRun,
    ToolCallSpec,
    TurnResult,
)
from actant.runtime.types.threads import ABANDONED, AgentRun, AgentThread, RunStatus
from actant.tools.base import MetadataKey, ToolResult
from actant.tools.calls import ToolCallRecord, ToolCallStatus

FINISH_REMINDER = (
    "<finish_required>\n"
    "This run ends only when you call `finish` with your summary and deliverable paths, "
    "or when a tool result is terminal. Call `finish` now, or keep working with your tools.\n"
    "</finish_required>"
)
STOPPED_WITHOUT_FINISHING = "stopped without finishing"
_REMINDER = "finish_reminder"
#: How long an app may take to say what an agent is, inside a run's 30 s to open.
_RESOLVE_S = 20.0

logger = logging.getLogger(__name__)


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


@dataclass(frozen=True)
class _Request:
    """One model call: what to send, or why the context must be compacted first."""

    messages: list[Message]
    compact: CompactionTrigger | None = None
    #: Past the lower mark at which a background summary starts.
    ahead: CompactionTrigger | None = None


class RunActivities:
    """Activities for the lifecycle and LLM turns of an agent run."""

    def __init__(self, context: ActivityContext) -> None:
        self.context = context
        self.compaction = CompactionActivities(context)

    @activity.defn(name=ActivityName.START_RUN)
    async def start_run(self, payload: StartRunInput) -> StartedRun | None:
        """Create the run projection, and say how many turns this thread has had. ``None``,
        creating nothing, when no message is queued for it.

        The count is returned because the workflow cannot keep it any more. A
        thread now ends when its work is done and restarts on the next
        message, so anything held only in workflow memory resets -- and turn
        numbering that restarts at one repeats numbers within a thread. The
        store has the real count, and this activity already runs once before
        every run, so reading it here costs nothing extra.
        """
        runs = self.context.stores.runs
        if not await runs.wanted(payload.agent_id, payload.thread_id, payload.run_id):
            return None
        started = await self._plan(payload)
        # Idempotent: a retried start finds the run its first attempt created.
        run = await runs.create_for_queued(
            payload.agent_id,
            payload.thread_id,
            run_id=payload.run_id,
            max_turns=started.max_turns,
        )
        if run is None:
            return None
        thread = await self.context.stores.threads.get(payload.agent_id, payload.thread_id)
        return replace(started, turn_count=thread.turn_count, max_turns=run.max_turns)

    async def _plan(self, payload: StartRunInput) -> StartedRun:
        """What the agent gives the run, or why it cannot take a turn: a thread set up
        wrong gets a failed run that says so."""
        try:
            agent = await self._resolve(payload.agent_id, payload.thread_id)
        except Exception as error:  # noqa: BLE001 -- the app's own code
            return StartedRun(error=str(error) or repr(error))
        return StartedRun(
            max_turns=max(1, agent.max_turns_per_thread),
            settings=agent.settings,
            error=self._missing_summarizer(agent),
        )

    def _missing_summarizer(self, agent: AgentDefinition) -> str | None:
        """Said before the first turn, not once a run has grown enough to compact."""
        compaction = agent.context_compaction
        if compaction is None or compaction.summarizer in {None, *self.context.summarizers}:
            return None
        return (
            f"no summarizer named {compaction.summarizer!r} is registered: "
            "CompactionConfig.summarizer names a client the worker registers "
            "(AgentRuntime(summarizers=...))"
        )

    async def _resolve(self, agent_id: str, thread_id: str) -> AgentDefinition:
        async with asyncio.timeout(_RESOLVE_S):
            return await self.context.agent(agent_id, thread_id)

    @activity.defn(name=ActivityName.RUN_TURN)
    async def run_turn(self, payload: RunTurnInput) -> TurnResult:
        """Invoke the LLM once and atomically persist its assistant turn.

        Attempted again only when its worker was lost (the workflow's
        ``_LOST_TURN_RETRY``): every failure in here is final, so a model error is
        never retried by Temporal. A later attempt picks up from what an earlier one
        stored: an answer already stored is not asked for again, and a message
        already taken keeps its place.
        """
        async with heartbeating():
            try:
                again = activity.in_activity() and activity.info().attempt > 1
                if again and (stored := await self._stored_turn(payload)) is not None:
                    return stored
                return await self._run_turn(payload)
            except ApplicationError as error:
                if error.non_retryable:
                    raise
                raise ApplicationError(str(error), type=error.type, non_retryable=True) from error
            except Exception as error:  # noqa: BLE001 -- the activity boundary
                raise ApplicationError(
                    str(error), type=type(error).__name__, non_retryable=True
                ) from error

    async def _run_turn(self, payload: RunTurnInput) -> TurnResult:
        phases = _Phases()
        agent = await self.context.agent(payload.agent_id, payload.thread_id)
        phases.end("resolve")
        thread = await self.context.stores.threads.get(payload.agent_id, payload.thread_id)
        run = await self.context.stores.runs.get(payload.run_id)
        phases.end("load")
        events = self.context.events(
            thread,
            run_id=payload.run_id,
            turn_id=payload.turn_id,
            turn_index=payload.turn_index,
            stream_interval_s=agent.stream_interval_s,
        )
        if payload.summary is not None:
            await self._store_ready_summary(payload, payload.summary)
            phases.end("summary")

        inbound = (
            await self.context.stores.messages.queued(payload.agent_id, payload.thread_id)
            if payload.take_queued
            else []
        )
        # A compacting thread measures before taking new messages, so that when
        # it compacts they land after the compaction row.
        measuring = payload.context_compaction is not None and not payload.compacted
        if not measuring:
            await self._take(payload, inbound, events)
            phases.end("inbound")
        reason = await self._refusal(payload)
        if self.context.turn_gate is not None:
            phases.end("gate")
        if reason is not None:
            return TurnResult(
                turn_id=payload.turn_id, turn_index=payload.turn_index, stop_reason=reason
            )

        request = await self._request(payload, agent, inbound if measuring else [], phases)
        if request.compact is not None:
            # Nothing is sent or stored: the workflow compacts, then runs this
            # turn again with the same new messages.
            return TurnResult(
                turn_id=payload.turn_id, turn_index=payload.turn_index, compaction=request.compact
            )
        if measuring:
            await self._take(payload, inbound, events)
            phases.end("inbound")

        await events.on_turn_start(payload.turn_index, payload.turn_id)
        phases.end("events")
        phases.log(payload.agent_id, payload.turn_index)
        only = agent.final_tools if run.turn_count + 1 >= run.max_turns else ()
        try:
            answer = await agent.complete(request.messages, events, only=only)
        except StreamCancelled as exc:
            raise ApplicationError("turn cancelled", non_retryable=True) from exc
        records = _tool_records(payload, answer, only)
        return await self._save_answer(payload, agent, answer, records, events, request.ahead)

    async def _store_ready_summary(self, payload: RunTurnInput, summary: ContextSummary) -> None:
        """Store a finished background summary before this turn's messages, so they land
        after its row."""
        config = payload.context_compaction
        await self.compaction.store(
            payload.agent_id,
            payload.thread_id,
            payload.run_id,
            summary,
            config.keep if config is not None else [],
            turn_id=payload.turn_id,
            turn_index=payload.turn_index,
        )

    async def _refusal(self, payload: RunTurnInput) -> str | None:
        """Why the app's gate refuses this turn. One run again after compaction was
        already admitted."""
        if self.context.turn_gate is None or payload.compacted or payload.admitted:
            return None
        return await self.context.turn_gate(
            TurnStart(
                agent_id=payload.agent_id,
                thread_id=payload.thread_id,
                run_id=payload.run_id,
                turn_id=payload.turn_id,
                turn_index=payload.turn_index,
            )
        )

    async def _request(
        self,
        payload: RunTurnInput,
        agent: AgentDefinition,
        untaken: list[Message],
        phases: _Phases,
    ) -> _Request:
        """The messages to send, ``untaken`` ones last, and whether they cross a limit."""
        config = payload.context_compaction
        stores = self.context.stores
        if config is None:
            history = await stores.messages.list_for_thread(payload.agent_id, payload.thread_id)
            # A compaction row, left by an earlier setting, is never sent.
            view, model_view = [m for m in history if m.kind == "message"], None
        else:
            history = await stores.messages.list_for_model(payload.agent_id, payload.thread_id)
            model_view = build_view(history)
            view = model_view.messages + untaken
        phases.end("history")
        messages = await self.context.prepare(
            view,
            payload.agent_id,
            payload.thread_id,
            payload.run_id,
            payload.turn_id,
            max_images=image_cap(agent, config),
        )
        phases.end("assets")
        if config is None or model_view is None or payload.compacted:
            return _Request(messages)
        compact = compaction_trigger(agent, config, model_view, view, messages)
        if compact is not None or config.background is None:
            return _Request(messages, compact=compact)
        ahead = compaction_trigger(agent, config, model_view, view, messages, ahead=True)
        return _Request(messages, ahead=ahead)

    async def _save_answer(
        self,
        payload: RunTurnInput,
        agent: AgentDefinition,
        answer: Message,
        records: list[ToolCallRecord],
        events: RuntimeEvents,
        ahead: CompactionTrigger | None,
    ) -> TurnResult:
        """Store the answer with its tool calls, then announce them."""
        # A task agent does not end by silence. The run reminds it once, in the transcript.
        reminder = None
        if _is_silent(agent, records) and not await self.context.stores.messages.tagged(
            payload.run_id, _REMINDER
        ):
            reminder = Message(role="user", content=FINISH_REMINDER, tag=_REMINDER)
        turn = await self.context.stores.runs.save_turn(
            payload.run_id, payload.turn_id, answer, records, reminder=reminder
        )
        if turn is None:
            stored = await self._stored_turn(payload)
            assert stored is not None
            return stored

        await events.on_assistant_message(turn.answer)
        for record in turn.tool_calls:
            await events.on_tool_call(record.id, record.name, record.args)
        if reminder is not None:
            await events.on_user_message(FINISH_REMINDER)
        return _turn_result(payload, agent, turn.tool_calls, reminder is not None, ahead)

    async def _stored_turn(self, payload: RunTurnInput) -> TurnResult | None:
        """The result of a turn an earlier attempt stored before its worker was lost."""
        stored = await self.context.stores.messages.list_for_turn(
            payload.agent_id, payload.thread_id, payload.turn_id
        )
        answer = next((m for m in stored if m.role == "assistant"), None)
        if answer is None:
            return None
        agent = await self.context.agent(payload.agent_id, payload.thread_id)
        by_id = {r.id: r for r in await self.context.stores.tool_calls.get_by_run(payload.run_id)}
        # In the order the model asked for them, as the first attempt returned them.
        records = [by_id[call.id] for call in answer.tool_calls or []]
        logger.info(
            "actant.turn.resumed agent=%s thread=%s turn=%s tool_calls=%d",
            payload.agent_id,
            payload.thread_id,
            payload.turn_index,
            len(records),
        )
        return _turn_result(payload, agent, records, stored[-1].tag == _REMINDER, None)

    async def _take(
        self, payload: RunTurnInput, inbound: list[Message], events: RuntimeEvents
    ) -> None:
        await self.context.stores.messages.take(
            inbound, run_id=payload.run_id, turn_id=payload.turn_id
        )
        for message in inbound:
            await events.on_user_message(cast(str | list[Block], message.content))

    @activity.defn(name=ActivityName.FINALIZE_RUN)
    async def finalize_run(self, payload: FinalizeRunInput) -> FinalizedRun:
        """End the run. With nobody to tell, observers are notified here."""
        run = await self.context.stores.runs.finish(
            payload.run_id,
            _RUN_STATUS[payload.outcome],
            stop_reason=payload.stop_reason,
        )
        outcome = payload.outcome if run is None else _OUTCOME[run.status]
        thread = await self.context.stores.threads.get_or_create(
            payload.agent_id, payload.thread_id
        )
        if self.context.run_completion_handler is not None or thread.parent_tool_call_id:
            return FinalizedRun(outcome, notify=True)
        await self._on_complete(thread, replace(payload, outcome=outcome))
        return FinalizedRun(outcome, notify=False)

    @activity.defn(name=ActivityName.NOTIFY_RUN_COMPLETED)
    async def notify_run_completed(self, payload: FinalizeRunInput) -> None:
        """Tell the completion handler of a finalized run, then the thread that delegated it,
        then observers.

        A regular activity, not a local one: the handler may message this thread, and a
        message landing in the workflow task that stops the thread fails that task, which
        would run a local activity, and so the handler, again.
        """
        # Deliverables are read back from the run's tool calls, so a retried
        # notification reports the same list.
        artifacts: list[dict[str, object]] = []
        for record in await self.context.stores.tool_calls.get_by_run(payload.run_id):
            raw = record.result if isinstance(record.result, dict) else {}
            metadata = raw.get("metadata")
            refs = metadata.get(MetadataKey.ARTIFACTS) if isinstance(metadata, dict) else None
            if isinstance(refs, list):
                artifacts.extend(ref for ref in refs if isinstance(ref, dict))

        completion = RunCompletion(
            agent_id=payload.agent_id,
            thread_id=payload.thread_id,
            run_id=payload.run_id,
            outcome=payload.outcome,
            stop_reason=payload.stop_reason,
            artifacts=tuple(artifacts),
        )
        thread = await self.context.stores.threads.get_or_create(
            payload.agent_id, payload.thread_id
        )
        async with heartbeating():
            if self.context.run_completion_handler is not None:
                await self.context.run_completion_handler(completion)
            if self.context.runtime is not None:
                await report(self.context.runtime, completion, thread)
        await self._on_complete(thread, payload)

    @activity.defn(name=ActivityName.OPEN_THREAD)
    async def open_thread(self, payload: ThreadRef) -> OpenedThread:
        """What an earlier execution of the thread's workflow left owed, and the settings to
        do it with. An agent that cannot be resolved has the defaults: its next run says why."""
        runs = await self.context.stores.runs.unsettled(payload.agent_id, payload.thread_id)
        unsettled = [_left(run) for run in runs]
        try:
            agent = await self._resolve(payload.agent_id, payload.thread_id)
        except Exception:  # noqa: BLE001 -- the app's own code
            logger.warning("could not resolve agent %s", payload.agent_id, exc_info=True)
            return OpenedThread(unsettled)
        return OpenedThread(unsettled, agent.settings)

    @activity.defn(name=ActivityName.SETTLE_RUN)
    async def settle_run(self, run_id: str) -> None:
        await self.context.stores.runs.settle(run_id)

    async def _on_complete(self, thread: AgentThread, payload: FinalizeRunInput) -> None:
        await self.context.events(thread, run_id=payload.run_id).on_complete(
            success=payload.outcome is RunOutcome.COMPLETED,
            reason=payload.stop_reason or payload.outcome,
            message="",
        )


def _left(run: AgentRun) -> FinalizeRunInput:
    """How an earlier execution's run ends. One left open failed when that execution ended."""
    return FinalizeRunInput(
        agent_id=run.agent_id,
        thread_id=run.thread_id,
        run_id=run.id,
        outcome=_OUTCOME.get(run.status, RunOutcome.FAILED),
        turn_count=run.turn_count,
        stop_reason=ABANDONED if run.status is RunStatus.ACTIVE else run.stop_reason,
    )


def _tool_records(
    payload: RunTurnInput, answer: Message, only: tuple[str, ...]
) -> list[ToolCallRecord]:
    group_id = new_id("group")[:12]
    return [_tool_record(payload, group_id, call, only) for call in answer.tool_calls or []]


def _tool_record(
    payload: RunTurnInput, group_id: str, call: LLMToolCall, only: tuple[str, ...]
) -> ToolCallRecord:
    """The call as asked for. One outside ``only``, or whose arguments cannot be read, is
    over before it starts: the model is told, and the tool never sees a guess."""
    record = ToolCallRecord(
        id=call.id,
        group_id=group_id,
        run_id=payload.run_id,
        agent_id=payload.agent_id,
        thread_id=payload.thread_id,
        turn_id=payload.turn_id,
        turn_index=payload.turn_index,
        name=call.function.name,
        args={},
    )
    refusal = ""
    try:
        record.args = parse_arguments(call.function.arguments or "{}")
    except ValueError as error:
        refusal = f"Its arguments: {error}"
    if only and record.name not in only:
        refusal = f"This is the run's last turn, which may call only {', '.join(only)}."
    if refusal:
        record.status = ToolCallStatus.BLOCKED
        record.result = ToolResult.fail(f"The call was not run. {refusal}").to_dict()
    return record


def _is_silent(agent: AgentDefinition, records: list[ToolCallRecord]) -> bool:
    """A task agent answered without a tool call: it neither worked nor finished."""
    return agent.completion == "terminal" and not records


def _turn_result(
    payload: RunTurnInput,
    agent: AgentDefinition,
    records: list[ToolCallRecord],
    reminded: bool,
    ahead: CompactionTrigger | None,
) -> TurnResult:
    """What the workflow does after a stored turn. ``reminded``: by this turn."""
    stopped = _is_silent(agent, records) and not reminded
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
        goes_on=reminded,
        stop_reason=STOPPED_WITHOUT_FINISHING if stopped else None,
        summarize=ahead,
    )


_RUN_STATUS = {
    RunOutcome.COMPLETED: RunStatus.IDLE,
    RunOutcome.EXHAUSTED: RunStatus.EXHAUSTED,
    RunOutcome.FAILED: RunStatus.FAILED,
    RunOutcome.CANCELLED: RunStatus.CANCELLED,
}
_OUTCOME = {status: outcome for outcome, status in _RUN_STATUS.items()}
