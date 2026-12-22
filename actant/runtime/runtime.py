"""One Temporal runtime: commands, queries, and activity hosting."""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Awaitable, Mapping, Sequence
from datetime import timedelta
from uuid import UUID
import temporalio.client
import temporalio.worker
import temporalio.service
from temporalio.exceptions import WorkflowAlreadyStartedError

from actant.infra.blocks import Block
from actant.core import JSONObject
from actant.llm.base import LLMClient
from actant.runtime.completion import RunCompletionHandler
from actant.runtime.events.publisher import EventSink, EventSource
from actant.runtime.gate import TurnGate
from actant.runtime.exceptions import (
    ThreadNotFoundError,
    ToolCallNotFoundError,
    ToolCallNotWaitingError,
)
from actant.runtime.interfaces.stores import RuntimeStores
from actant.runtime.temporal.activities import TemporalRuntimeActivities
from actant.runtime.temporal.activities.context import (
    ActivityContext,
    AgentResolver,
    MessagePreprocessor,
)
from actant.runtime.temporal.types import (
    SignalName,
    TemporalRuntimeConfig,
    ThreadInput,
    ThreadStateView,
)
from actant.runtime.temporal.workflow import WORKFLOWS, AgentThreadWorkflow
from actant.runtime.thread import ThreadHandle
from actant.runtime.types.threads import AgentThread, RunStatus, ThreadLinks, ThreadStatus
from actant.infra.sandbox.access import SandboxAccess
from actant.tools.admission import ToolResolution
from actant.tools.calls import TERMINAL, ToolCallRecord, ToolCallStatus
from actant.infra.sandbox.base import ArtifactSink
from actant.infra.sandbox.registry import SandboxRegistry
from actant.infra.assets import AssetResolver, AssetStore
from actant.infra.temporal import WORKFLOW_RUNNER

logger = logging.getLogger(__name__)

#: The key of the message a thread was spawned with.
SPAWN_KEY = "actant:spawn"


class AgentRuntime:
    """Submit and observe threads, and optionally execute them through Temporal.

    The caller owns the injected Temporal connection and service adapters. An API
    process needs only the client and stores. Execution also requires resolve_agent.
    """

    def __init__(
        self,
        *,
        client: temporalio.client.Client,
        stores: RuntimeStores,
        config: TemporalRuntimeConfig | None = None,
        resolve_agent: AgentResolver | None = None,
        sandboxes: SandboxRegistry | None = None,
        assets: AssetResolver | None = None,
        asset_store: AssetStore | None = None,
        artifact_sink: ArtifactSink | None = None,
        event_source: EventSource | None = None,
        event_sink: EventSink | None = None,
        turn_gate: TurnGate | None = None,
        run_completion_handler: RunCompletionHandler | None = None,
        message_preprocessor: MessagePreprocessor | None = None,
        compaction_instructions: str = "",
        summarizers: Mapping[str, LLMClient] | None = None,
    ) -> None:
        self.client = client
        self.stores = stores
        self.config = config or TemporalRuntimeConfig()
        self.event_source = event_source
        self._context = ActivityContext(
            stores=stores,
            resolve_agent=resolve_agent,
            sandboxes=sandboxes,
            assets=assets,
            asset_store=asset_store,
            artifact_sink=artifact_sink,
            event_sink=event_sink,
            turn_gate=turn_gate,
            run_completion_handler=run_completion_handler,
            message_preprocessor=message_preprocessor,
            compaction_instructions=compaction_instructions,
            summarizers=summarizers,
            cancel_children=self._cancel_children,
        )
        self._running = False
        self._worker: temporalio.worker.Worker | None = None

    async def run_worker(self) -> None:
        """Poll until shutdown or cancellation. Injected resources remain caller-owned."""
        if self._context.resolve_agent is None:
            raise ValueError("run_worker requires resolve_agent")
        if self._running:
            raise RuntimeError("this runtime is already polling")
        self._running = True
        waking = asyncio.create_task(self._attend())
        try:
            activities = TemporalRuntimeActivities(self._context)
            self._worker = temporalio.worker.Worker(
                self.client,
                task_queue=self.config.task_queue,
                workflows=WORKFLOWS,
                workflow_runner=WORKFLOW_RUNNER,
                activities=activities.all,
                max_concurrent_activities=self.config.max_concurrent_activities,
                graceful_shutdown_timeout=timedelta(
                    seconds=self.config.graceful_shutdown_timeout_seconds
                ),
            )
            await self._worker.run()
        finally:
            waking.cancel()
            self._worker = None
            self._running = False

    async def shutdown(self) -> None:
        """Stop polling and await activity shutdown; does not drain whole workflows.

        In-flight activities receive the configured grace period before cancellation.
        Both this call and run_worker return after worker shutdown completes.
        Calling without an active worker is harmless.
        """
        worker = self._worker
        if worker is not None:
            await worker.shutdown()

    def thread(self, agent_id: str, thread_id: str | UUID) -> ThreadHandle:
        return ThreadHandle(self, agent_id=agent_id, thread_id=str(thread_id))

    def workflow_id(self, agent_id: str, thread_id: str) -> str:
        """The stable handle returned by send_message, even if its wake is interrupted."""
        # The agent's own hyphens are escaped, so the next one ends it.
        agent = agent_id.replace("%", "%25").replace("-", "%2D")
        return f"{self.config.workflow_id_prefix}-{agent}-{thread_id}"

    async def send_message(
        self,
        agent_id: str,
        thread_id: str,
        content: str | list[Block],
        *,
        parent_thread_id: str | None = None,
        parent_run_id: str | None = None,
        tag: str | None = None,
        key: str | None = None,
        sandbox_id: str | None = None,
        sandbox_access: SandboxAccess | None = None,
        wake_cancelled: bool = True,
    ) -> str:
        """Queue a message for the thread, and wake it.

        The message is stored before the thread is signalled, so a send that raises can be
        made again: with a ``key``, a thread takes one message however often it is sent.
        Reusing a key with different content or a different tag raises MessageConflict.

        ``wake_cancelled=False`` is for a message no person sent, a finished subagent's
        result above all: a thread whose last run was cancelled keeps it and starts nothing.

        ``parent_thread_id`` marks the thread as a subagent's; pass it when
        starting a sub-thread so the runtime records the link and its tools
        see ``CallContext.parent_thread_id``. A tool passes its ``CallContext.run_id`` as
        ``parent_run_id``: once that run has ended the send raises ``RunClosedError``, so a
        tool still stopping starts nothing its cancel would miss. ``sandbox_id`` names a sandbox the
        caller opened (``SandboxRegistry.open``) for the thread to work in; it is
        recorded on the thread and the thread never closes it.
        ``sandbox_access`` is what this thread may write in it, in place of the agent
        definition's (``SandboxAccess``); recorded like ``sandbox_id``.

        Uses ``signal_with_start`` so the workflow is created on first
        contact and signalled on every subsequent call. Idempotent:
        re-sending starts no new execution if one is already running.
        """
        links = ThreadLinks(
            self.config.task_queue,
            parent_thread_id,
            parent_run_id,
            sandbox_id=sandbox_id,
            sandbox_access=sandbox_access,
        )
        queued = await self.stores.messages.enqueue(
            agent_id,
            thread_id,
            content,
            tag=tag,
            key=key,
            wake_cancelled=wake_cancelled,
            links=links,
        )
        if queued:
            await self._wake(agent_id, thread_id)
        # Signals don't have ids in Temporal; return the workflow id as
        # a stable handle the caller can correlate against.
        return self.workflow_id(agent_id, thread_id)

    async def _wake(self, agent_id: str, thread_id: str) -> None:
        await self.client.start_workflow(
            AgentThreadWorkflow.run,
            self._thread_input(agent_id, thread_id),
            id=self.workflow_id(agent_id, thread_id),
            task_queue=self.config.task_queue,
            start_signal=SignalName.WAKE,
        )

    async def _attend(self) -> None:
        """Until cancelled: see to the threads that are owed something. A sender stopped
        before waking one, or its workflow was ended from outside, or missed a cancel or a
        person's answer."""
        every_s = self.config.attend_every_s
        while True:
            await asyncio.sleep(every_s)
            try:
                owed = await self.stores.threads.unattended(
                    self.config.task_queue, older_than_s=every_s
                )
            except Exception:  # noqa: BLE001 -- the stores are away: next time
                logger.warning("could not look for waiting threads", exc_info=True)
                continue
            for thread in owed:
                try:
                    await self._attend_to(thread)
                except Exception:  # noqa: BLE001 -- the others are still owed
                    logger.warning("could not attend to thread %s", thread.id, exc_info=True)

    async def _attend_to(self, thread: AgentThread) -> None:
        try:
            await self.client.start_workflow(
                AgentThreadWorkflow.run,
                self._thread_input(thread.agent_id, thread.id),
                id=self.workflow_id(thread.agent_id, thread.id),
                task_queue=self.config.task_queue,
            )
        except WorkflowAlreadyStartedError:
            for run in await self.stores.runs.unsettled(thread.agent_id, thread.id):
                if run.status is RunStatus.CANCELLED:
                    await self._stop_workflow_run(thread.agent_id, thread.id, run.id)
            for call in await self.stores.tool_calls.get_open_for_thread(
                thread.agent_id, thread.id
            ):
                if call.status is ToolCallStatus.WAITING and call.resolution is not None:
                    await self._say_answered(call)
        else:
            logger.warning("started thread %s for work it had left", thread.id)

    async def spawn(
        self,
        agent_id: str,
        thread_id: str,
        content: str | list[Block],
        *,
        parent_thread_id: str | None = None,
        parent_run_id: str | None = None,
        tag: str | None = None,
        sandbox_id: str | None = None,
        sandbox_access: SandboxAccess | None = None,
    ) -> None:
        """Start a thread with its first message. Spawning the same thread again does nothing.

        The brief has a key of its own, so a caller that runs again (a worker restart, a
        replayed activity) cannot deliver it twice. Later messages to the thread go through
        ``send_message``, whose other arguments these are.
        """
        await self.send_message(
            agent_id,
            thread_id,
            content,
            parent_thread_id=parent_thread_id,
            parent_run_id=parent_run_id,
            tag=tag,
            key=SPAWN_KEY,
            sandbox_id=sandbox_id,
            sandbox_access=sandbox_access,
        )

    def _thread_input(self, agent_id: str, thread_id: str) -> ThreadInput:
        return ThreadInput(
            agent_id=agent_id,
            thread_id=thread_id,
            max_turns_per_run=self.config.max_turns_per_run,
            external_resolution_timeout_seconds=self.config.external_resolution_timeout_seconds,
            history_size_threshold=self.config.history_size_threshold,
            interleave_inbox=self.config.interleave_inbox,
            context_compaction=self.config.context_compaction,
            activity_timeouts=self.config.activity_timeouts,
        )

    async def resolve_tool_call(
        self,
        agent_id: str,
        thread_id: str,
        tool_call_id: str,
        *,
        approved: bool | None = None,
        answer: str = "",
        payload: JSONObject | None = None,
    ) -> None:
        """Store a person's answer to a waiting call, then tell its workflow. The first answer
        stands, and a call that raised can be made again."""
        try:
            record = await self.stores.tool_calls.get(tool_call_id)
        except KeyError:
            raise ToolCallNotFoundError(tool_call_id) from None
        if record.agent_id != agent_id or record.thread_id != thread_id:
            raise ToolCallNotFoundError(tool_call_id)
        if record.status in TERMINAL:
            return
        if record.status is not ToolCallStatus.WAITING:
            raise ToolCallNotWaitingError(tool_call_id, record.status)
        resolution = ToolResolution(approved, answer, payload or {})
        await self.stores.tool_calls.answer(tool_call_id, resolution.to_dict())
        await self._say_answered(record)

    async def _say_answered(self, call: ToolCallRecord) -> None:
        handle = self.client.get_workflow_handle(self.workflow_id(call.agent_id, call.thread_id))
        await handle.signal(AgentThreadWorkflow.resolve_tool, call.id)

    async def cancel_thread(self, agent_id: str, thread_id: str) -> None:
        """Stop a thread's run and its descendants', across agents and workers.

        The run has ended when this returns, its open tool calls closed, and no turn or
        tool still in flight can add to it. A message sent before the cancel is kept and
        starts nothing; one sent after it starts the next run. With no run open the thread is
        cancelled all the same, so a child's late result does not start one. A cancel that
        raised can be made again.
        """
        try:
            run_id = await self.stores.threads.cancel(agent_id, thread_id)
        except KeyError as error:
            raise ThreadNotFoundError(thread_id) from error
        stopping = [self._cancel_children(thread_id)]
        if run_id is not None:
            stopping.append(self._stop_workflow_run(agent_id, thread_id, run_id))
        await _each(stopping)

    async def _stop_workflow_run(self, agent_id: str, thread_id: str, run_id: str) -> None:
        """Have the workflow drop the run's work in flight, if it is still on that run."""
        handle = self.client.get_workflow_handle(self.workflow_id(agent_id, thread_id))
        try:
            await handle.signal(AgentThreadWorkflow.cancel, run_id)
        except temporalio.service.RPCError as error:
            if error.status is not temporalio.service.RPCStatusCode.NOT_FOUND:
                raise  # NOT_FOUND: the workflow has closed, and nothing is in flight

    async def _cancel_children(self, thread_id: str, run_id: str | None = None) -> None:
        """All of a thread's children, or those ``run_id`` started. A finished child may
        itself have running delegated work."""
        children = await self.stores.threads.list_children(thread_id, run_id)
        await _each([self.cancel_thread(child.agent_id, child.id) for child in children])

    async def get_state(self, agent_id: str, thread_id: str) -> ThreadStateView:
        """What the stores say about this thread.

        Read from the stores rather than queried from the workflow. A thread
        ends when its work is done, and a closed workflow is only queryable
        while Temporal retains its history -- so the query answers for a
        while and then starts failing, which is worse than not working at
        all. The stores are the durable record and answer either way.
        """
        # ``get`` rather than ``get_or_create``: asking about a thread that
        # does not exist is a caller's mistake, and creating a row to answer
        # it turns a typo into a plausible-looking idle thread.
        thread = await self.stores.threads.get(agent_id, thread_id)
        return ThreadStateView(
            agent_id=agent_id,
            thread_id=thread_id,
            inbox_size=len(await self.stores.messages.queued(agent_id, thread_id)),
            turn_count_total=thread.turn_count,
            current_run_id=thread.active_run_id,
            cancelled=thread.status is ThreadStatus.CANCELLED,
        )


async def _each(stopping: Sequence[Awaitable[None]]) -> None:
    """All of them, though one fails; then its error."""
    for outcome in await asyncio.gather(*stopping, return_exceptions=True):
        if isinstance(outcome, BaseException):
            raise outcome
