"""One Temporal runtime: commands, queries, and activity hosting."""

from __future__ import annotations

import asyncio
import logging
import time
from collections.abc import Mapping
from contextlib import suppress
from datetime import timedelta
from uuid import UUID, uuid4
import temporalio.client
import temporalio.worker
import temporalio.service
from temporalio.common import WorkflowIDReusePolicy
from temporalio.exceptions import WorkflowAlreadyStartedError

from actant.infra.blocks import BLOCKS, Block
from actant.core import JSONObject
from actant.llm.base import LLMClient
import actant.runtime.stops as stops
from actant.runtime.stops import CancellationReceipt, CancellationState
from actant.runtime.temporal.stop_delivery import deliver
from actant.runtime.completion import RunCompletionHandler
from actant.runtime.events.publisher import EventSink, EventSource
from actant.runtime.gate import TurnGate
from actant.runtime.exceptions import (
    ThreadNotFoundError,
    ToolCallNotFoundError,
    ToolCallNotWaitingError,
)
import actant.runtime.admission as admission
from actant.runtime.admission import MessageReceipt
from actant.runtime.dispatch import wake
from actant.runtime.interfaces.receipts import Due
from actant.runtime.interfaces.stores import LockedThread, RuntimeStores
from actant.runtime.notifications import delivery_scope
from actant.runtime.temporal.activities import RunActivities, TemporalRuntimeActivities
from actant.runtime.temporal.activities.threads import ThreadActivities
from actant.runtime.temporal.activities.context import (
    ActivityContext,
    AgentResolver,
    MessagePreprocessor,
)
from actant.runtime.temporal.types import (
    ApplyThreadCancellationInput,
    DeferredToolResolution,
    InboundMessage,
    TemporalRuntimeConfig,
    ThreadInput,
    ThreadStateView,
)
from actant.runtime.temporal.workflow import WORKFLOWS, AgentThreadWorkflow
from actant.runtime.thread import ThreadHandle
from actant.runtime.types.threads import ThreadStatus
from actant.infra.sandbox.access import SandboxAccess
from actant.tools.calls import ToolCallStatus
from actant.infra.sandbox.base import ArtifactSink
from actant.infra.sandbox.registry import SandboxRegistry
from actant.infra.assets import AssetResolver, AssetStore
from actant.infra.temporal import WORKFLOW_RUNNER

logger = logging.getLogger(__name__)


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
            recovery = asyncio.create_task(self._recover_pending())
            try:
                await self._worker.run()
            finally:
                recovery.cancel()
                await asyncio.gather(recovery, return_exceptions=True)
        finally:
            self._worker = None
            self._running = False

    @property
    def _scope(self) -> str:
        namespace = getattr(self.client, "namespace", None)
        return delivery_scope(
            namespace if isinstance(namespace, str) else self.config.namespace,
            self.config.task_queue,
        )

    async def _recover_pending(self) -> None:
        while True:
            try:
                await self.reconcile_pending()
            except Exception:
                logger.exception("actant.recovery.scan_failed")
            await asyncio.sleep(10)

    async def reconcile_pending(self, *, limit: int = 32) -> int:
        """Check due work on this namespace and task queue. Never hold a lock across delivery."""
        return sum(
            await asyncio.gather(
                self._wake_pending(limit), self._notify_pending(limit), self._stop_pending(limit)
            )
        )

    async def _stop_pending(self, limit: int) -> int:
        before = time.time()
        due = await self.stores.due_receipts("stop", self._scope, before=before, limit=limit)
        count = 0
        for item in due:
            try:
                async with asyncio.timeout(20):
                    async with self.stores.thread_transaction(item.agent_id, item.thread_id) as tx:
                        target, claimed = await stops.claim(
                            tx, item.key, scope=self._scope, due_by=before
                        )
                    if claimed:
                        await self._finish_stop(target)
                        count += 1
            except Exception:
                logger.exception("actant.recovery.stop_failed thread=%s", item.thread_id)
        return count

    async def _wake_pending(self, limit: int) -> int:
        before = time.time()
        due = await self.stores.due_receipts("inbox", self._scope, before=before, limit=limit)
        count = 0
        for target in due:
            try:
                async with asyncio.timeout(20):
                    await wake(
                        self.stores,
                        self.client,
                        target,
                        scope=self._scope,
                        queue=self.config.task_queue,
                        due_by=before,
                    )
                count += 1
            except Exception:
                logger.exception("actant.recovery.wake_failed request=%s", target.key)
        return count

    async def _notify_pending(self, limit: int) -> int:
        if self._context.run_completion_handler is None:
            return 0
        before = time.time()
        due = await self.stores.due_receipts("completion", self._scope, before=before, limit=limit)
        runs = RunActivities(self._context)
        count = 0
        for target in due:
            try:
                async with asyncio.timeout(self.config.activity_timeouts.tool_s):
                    delivered = await runs.deliver_completion(
                        target.agent_id,
                        target.thread_id,
                        target.key,
                        scope=self._scope,
                        due_by=before,
                    )
                count += int(delivered)
            except Exception:
                logger.exception("actant.recovery.completion_failed run=%s", target.key)
        return count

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

    def _workflow_id(self, agent_id: str, thread_id: str) -> str:
        return f"{self.config.workflow_id_prefix}-{agent_id}-{thread_id}"

    async def send_message(
        self,
        agent_id: str,
        thread_id: str,
        content: str | list[Block],
        *,
        parent_thread_id: str | None = None,
        tag: str | None = None,
        key: str | None = None,
        sandbox_id: str | None = None,
        sandbox_access: SandboxAccess | None = None,
    ) -> str:
        """Accept a message and return the workflow ID, including on an identical retry.

        A key names one operation for this thread even across execution close.
        Use ``submit_message`` to get an individual receipt. An unacknowledged
        wake raises ``DeliveryPending`` with the committed receipt.
        """
        result = await self.submit_message(
            agent_id,
            thread_id,
            content,
            parent_thread_id=parent_thread_id,
            tag=tag,
            key=key,
            sandbox_id=sandbox_id,
            sandbox_access=sandbox_access,
        )
        return result.workflow_id

    async def submit_message(
        self,
        agent_id: str,
        thread_id: str,
        content: str | list[Block],
        *,
        parent_thread_id: str | None = None,
        tag: str | None = None,
        key: str | None = None,
        sandbox_id: str | None = None,
        sandbox_access: SandboxAccess | None = None,
    ) -> MessageReceipt:
        """Persist input before contacting Temporal. Reuse a key only for identical requests."""
        async with self.stores.thread_transaction(agent_id, thread_id) as tx:
            receipt = await self.admit_message(
                tx,
                content,
                parent_thread_id=parent_thread_id,
                tag=tag,
                key=key,
                sandbox_id=sandbox_id,
                sandbox_access=sandbox_access,
            )
        return await self.dispatch_message(receipt)

    async def admit_message(
        self,
        tx: LockedThread,
        content: str | list[Block],
        *,
        parent_thread_id: str | None = None,
        tag: str | None = None,
        key: str | None = None,
        sandbox_id: str | None = None,
        sandbox_access: SandboxAccess | None = None,
    ) -> MessageReceipt:
        """Stage an input with application writes. Dispatch only after leaving the transaction."""
        settings = self._thread_input(
            tx.agent_id, tx.thread_id, parent_thread_id, sandbox_id, sandbox_access
        )
        receipt, _ = await admission.accept(
            tx,
            settings,
            _inbound(content, tag, key),
            scope=self._scope,
            workflow_id=self._workflow_id(tx.agent_id, tx.thread_id),
        )
        return receipt

    async def dispatch_message(self, receipt: MessageReceipt) -> MessageReceipt:
        """Wake accepted work. A stale retry cannot create a second run."""
        return await wake(
            self.stores,
            self.client,
            Due(receipt.agent_id, receipt.thread_id, receipt.request_id),
            scope=self._scope,
            queue=self.config.task_queue,
        )

    async def message_receipt(
        self,
        agent_id: str,
        thread_id: str,
        *,
        key: str | None = None,
        request_id: str | None = None,
    ) -> MessageReceipt | None:
        """Read the current disposition without creating a missing thread."""
        if (key is None) == (request_id is None):
            raise ValueError("supply a key or request_id")
        if key is not None:
            request_id = admission.operation_id(agent_id, thread_id, key)
        assert request_id is not None
        try:
            await self.stores.threads.get(agent_id, thread_id)
        except KeyError:
            return None
        async with self.stores.thread_transaction(agent_id, thread_id) as tx:
            return await admission.lookup(tx, request_id)

    async def spawn(
        self,
        agent_id: str,
        thread_id: str,
        content: str | list[Block],
        *,
        parent_thread_id: str | None = None,
        tag: str | None = None,
        sandbox_id: str | None = None,
        sandbox_access: SandboxAccess | None = None,
    ) -> None:
        """Start a thread with its first message. Spawning the same thread again does nothing.

        Temporal refuses a second execution under the thread's workflow id, so a caller that
        runs again (a worker restart, a replayed activity) cannot deliver the brief twice.
        Later messages to the thread go through ``send_message``. ``sandbox_id`` and
        ``sandbox_access`` are as for ``send_message``.
        """
        inbox = [_inbound(content, tag)]
        with suppress(WorkflowAlreadyStartedError):
            await self.client.start_workflow(
                AgentThreadWorkflow.run,
                self._thread_input(
                    agent_id,
                    thread_id,
                    parent_thread_id,
                    sandbox_id,
                    sandbox_access,
                    inbox=inbox,
                ),
                id=self._workflow_id(agent_id, thread_id),
                task_queue=self.config.task_queue,
                id_reuse_policy=WorkflowIDReusePolicy.REJECT_DUPLICATE,
            )

    def _thread_input(
        self,
        agent_id: str,
        thread_id: str,
        parent_thread_id: str | None,
        sandbox_id: str | None,
        sandbox_access: SandboxAccess | None,
        *,
        inbox: list[InboundMessage] | None = None,
    ) -> ThreadInput:
        return ThreadInput(
            agent_id=agent_id,
            thread_id=thread_id,
            max_turns_per_run=self.config.max_turns_per_run,
            external_resolution_timeout_seconds=self.config.external_resolution_timeout_seconds,
            history_size_threshold=self.config.history_size_threshold,
            parent_thread_id=parent_thread_id,
            sandbox_id=sandbox_id,
            sandbox_access=sandbox_access,
            interleave_inbox=self.config.interleave_inbox,
            context_compaction=self.config.context_compaction,
            activity_timeouts=self.config.activity_timeouts,
            carry_inbox=inbox or [],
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
        """Signal a waiting thread workflow with an external tool result."""
        try:
            record = await self.stores.tool_calls.get(tool_call_id)
        except KeyError:
            raise ToolCallNotFoundError(tool_call_id) from None
        if record.agent_id != agent_id or record.thread_id != thread_id:
            raise ToolCallNotFoundError(tool_call_id)
        if record.status in {
            ToolCallStatus.COMPLETED,
            ToolCallStatus.BLOCKED,
            ToolCallStatus.FAILED,
        }:
            return
        if record.status is not ToolCallStatus.WAITING:
            raise ToolCallNotWaitingError(tool_call_id, record.status)
        client = self.client
        handle = client.get_workflow_handle(self._workflow_id(agent_id, thread_id))
        await handle.signal(
            AgentThreadWorkflow.resolve_tool,
            DeferredToolResolution(
                tool_call_id=tool_call_id,
                approved=approved,
                answer=answer,
                payload=payload or {},
            ),
        )

    async def cancellation_receipt(
        self, agent_id: str, thread_id: str, operation_id: str
    ) -> CancellationReceipt | None:
        """Read an earlier cancellation without selecting a new target."""
        try:
            await self.stores.threads.get(agent_id, thread_id)
        except KeyError:
            return None
        async with self.stores.thread_transaction(agent_id, thread_id) as tx:
            return await stops.lookup(tx, operation_id)

    async def cancel_thread(
        self,
        agent_id: str,
        thread_id: str,
        *,
        operation_id: str | None = None,
        request_id: str | None = None,
    ) -> CancellationReceipt:
        """Stop the observed run and its work, or the oldest unclaimed input when idle.

        Supply a request ID to target one admission or its owning run. Retrying
        with the same operation ID cannot select a replacement. Accepted delivery
        can still require cleanup on a worker.
        """
        try:
            await self.stores.threads.get(agent_id, thread_id)
        except KeyError:
            raise ThreadNotFoundError(thread_id) from None
        async with self.stores.thread_transaction(agent_id, thread_id) as tx:
            target = await stops.select(
                tx,
                operation_id=uuid4().hex if operation_id is None else operation_id,
                request_id=request_id,
                workflow_id=self._workflow_id(agent_id, thread_id),
                scope=self._scope,
            )
            target, claimed = await stops.claim(tx, target.operation_id, scope=self._scope)
        return await self._finish_stop(target) if claimed else target

    async def _finish_stop(self, target: CancellationReceipt) -> CancellationReceipt:
        agent_id, thread_id = target.agent_id, target.thread_id
        result, closed = await deliver(self.stores, self.client, target)
        if result.state == CancellationState.ACCEPTED:
            async with self.stores.thread_transaction(agent_id, thread_id) as tx:
                matched = await stops.owns(tx, result)
            if matched:
                await self._cancel_children(thread_id)
                if closed:
                    await ThreadActivities(self._context).release_resources(
                        ApplyThreadCancellationInput(agent_id, thread_id, result.run_id),
                        descendants=True,
                    )
                async with self.stores.thread_transaction(agent_id, thread_id) as tx:
                    await stops.acknowledge(tx, result.run_id, descendants=True)
                    return await stops.lookup(tx, result.operation_id) or result
        return result

    async def _cancel_children(self, thread_id: str) -> None:
        for child in await self.stores.threads.list_children(thread_id):
            if child.status == ThreadStatus.ACTIVE:
                await self.cancel_thread(child.agent_id, child.id)
            else:
                # Finished children may themselves have running delegated work.
                await self._cancel_children(child.id)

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
            # Only a running workflow knows its queue depth, and this no
            # longer asks one. Reported as unknown rather than zero, because
            # a message arriving mid-run does queue and zero would be a lie.
            inbox_size=None,
            turn_count_total=thread.turn_count,
            current_run_id=thread.active_run_id,
            cancelled=thread.status is ThreadStatus.CANCELLED,
        )


def _inbound(
    content: str | list[Block], tag: str | None, key: str | None = None
) -> InboundMessage:
    return InboundMessage(
        content=BLOCKS.dump_python(content, mode="json") if isinstance(content, list) else content,
        tag=tag,
        key=key,
    )
