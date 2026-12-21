"""One Temporal runtime: commands, queries, and activity hosting."""

from __future__ import annotations

import asyncio
import logging
import time
from collections.abc import Mapping
from dataclasses import replace
from datetime import timedelta
from uuid import UUID, uuid4
import temporalio.client
import temporalio.worker
import temporalio.service

from actant.infra.blocks import BLOCKS, Block
from actant.core import JSONObject
from actant.llm.base import LLMClient
import actant.runtime.addresses as addresses
import actant.runtime.abandoned as abandoned
from actant.runtime.temporal.generations import CHECK_INTERVAL
from actant.runtime.resolutions import waiting_workflow
import actant.runtime.stops as stops
from actant.runtime.stops import CancellationReceipt
from actant.runtime.snapshot import ThreadSnapshot, observe
from actant.runtime.temporal.stop_delivery import deliver
from actant.runtime.completion import RunCompletion, RunCompletionHandler
from actant.runtime.events.publisher import EventSink, EventSource
from actant.runtime.gate import TurnGate
from actant.runtime.exceptions import (
    ThreadNotFoundError,
)
import actant.runtime.admission as admission
import actant.runtime.notes as notes
import actant.runtime.descendants as descendants
import actant.runtime.delegation as delegation
import actant.runtime.reports as reports
from actant.tools.base import CallContext
import actant.runtime.lineage as lineage
import actant.runtime.resources as resources
from actant.runtime.admission import MessageReceipt
from actant.runtime.dispatch import recover_wake, wake
from actant.runtime.dispatch import RETRY_AFTER as WAKE_RETRY
from actant.runtime.recovery import defer_failure
from actant.runtime.interfaces.receipts import Due, Receipt
from actant.runtime.interfaces.stores import LockedThread, RuntimeStores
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
        cancellation_handler: stops.CancellationHandler | None = None,
        message_preprocessor: MessagePreprocessor | None = None,
        compaction_instructions: str = "",
        summarizers: Mapping[str, LLMClient] | None = None,
    ) -> None:
        self.client = client
        self.stores = stores
        self.config = config or TemporalRuntimeConfig()
        self.event_source = event_source
        self.cancellation_handler = cancellation_handler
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
            cancel_descendants=self._cancel_descendants,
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
        return addresses.delivery_scope(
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
                self._wake_pending(limit),
                self._notify_pending(limit),
                self._notify_confirmations(limit),
                self._stop_pending(limit),
                self._retire_pending(limit),
                self._check_owners(limit),
            )
        )

    async def _check_owners(self, limit: int) -> int:
        before = time.time()
        due = await self.stores.due_receipts("owner", self._scope, before=before, limit=limit)
        count = 0
        for item in due:
            try:
                async with asyncio.timeout(20):
                    count += int(
                        await abandoned.check(
                            self.stores, self.client, item, scope=self._scope, due_by=before
                        )
                    )
            except Exception as error:
                await defer_failure(
                    self.stores,
                    "owner",
                    item,
                    error,
                    scope=self._scope,
                    due_by=before,
                    delay=CHECK_INTERVAL,
                )
        return count

    async def _notify_confirmations(self, limit: int) -> int:
        handler = self.cancellation_handler
        if handler is None:
            return 0
        before = time.time()
        due = await self.stores.due_receipts(
            stops.CANCELLATION_NOTICE, self._scope, before=before, limit=limit
        )
        count = 0
        timeout = self.config.activity_timeouts.tool_s
        for item in due:
            try:
                async with asyncio.timeout(timeout):
                    delivered = await stops.notify(
                        self.stores,
                        item,
                        handler,
                        scope=self._scope,
                        due_by=before,
                        lease=timeout + 5,
                    )
                count += int(delivered)
            except Exception:
                logger.exception("actant.recovery.confirmation_failed thread=%s", item.thread_id)
        return count

    async def _retire_pending(self, limit: int) -> int:
        before = time.time()
        due = await self.stores.due_receipts("retirement", self._scope, before=before, limit=limit)
        count = 0
        for item in due:
            try:
                async with asyncio.timeout(self.config.activity_timeouts.tool_s):
                    count += int(
                        await resources.retire(
                            self.stores,
                            self._context.sandboxes,
                            item,
                            scope=self._scope,
                            due_by=before,
                        )
                    )
            except Exception:
                logger.exception("actant.recovery.release_failed run=%s", item.key)
        return count

    async def _stop_pending(self, limit: int) -> int:
        before = time.time()
        due = await self.stores.due_receipts("stop", self._scope, before=before, limit=limit)
        count = 0
        for item in due:
            try:
                async with asyncio.timeout(20):
                    async with self.stores.thread_transaction(item.agent_id, item.thread_id) as tx:
                        _, claimed = await stops.claim(
                            tx, item.key, scope=self._scope, due_by=before
                        )
                    if claimed:
                        await self._finish_stop(claimed)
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
                    handled = await recover_wake(
                        self.stores,
                        self.client,
                        target,
                        scope=self._scope,
                        queue=self.config.task_queue,
                        due_by=before,
                    )
                count += int(handled)
            except Exception as error:
                await defer_failure(
                    self.stores,
                    "inbox",
                    target,
                    error,
                    scope=self._scope,
                    due_by=before,
                    delay=WAKE_RETRY,
                )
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
        return addresses.workflow(self.config.workflow_id_prefix, agent_id, thread_id)

    def _legacy_workflow_id(self, agent_id: str, thread_id: str) -> str:
        return addresses.legacy(self.config.workflow_id_prefix, agent_id, thread_id)

    async def send_message(
        self,
        agent_id: str,
        thread_id: str,
        content: str | list[Block],
        *,
        parent_thread_id: str | None = None,
        parent_agent_id: str | None = None,
        parent_run_id: str | None = None,
        parent_turn_id: str | None = None,
        parent_tool_call_id: str | None = None,
        tag: str | None = None,
        key: str | None = None,
        require_new: bool = False,
        sandbox_id: str | None = None,
        sandbox_access: SandboxAccess | None = None,
    ) -> str:
        """Accept a message and return the workflow ID, including on an identical retry.

        A key names one operation for this thread even across execution close.
        Use ``submit_message`` to get an individual receipt. An unacknowledged
        wake raises ``DeliveryPending`` with the committed receipt. Use ``require_new``
        to signal an identical retry with ``MessageAlreadyAccepted`` before dispatch.
        """
        result = await self.submit_message(
            agent_id,
            thread_id,
            content,
            parent_thread_id=parent_thread_id,
            parent_agent_id=parent_agent_id,
            parent_run_id=parent_run_id,
            parent_turn_id=parent_turn_id,
            parent_tool_call_id=parent_tool_call_id,
            tag=tag,
            key=key,
            require_new=require_new,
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
        parent_agent_id: str | None = None,
        parent_run_id: str | None = None,
        parent_turn_id: str | None = None,
        parent_tool_call_id: str | None = None,
        tag: str | None = None,
        key: str | None = None,
        require_new: bool = False,
        sandbox_id: str | None = None,
        sandbox_access: SandboxAccess | None = None,
    ) -> MessageReceipt:
        """Persist input before contacting Temporal. Reuse a key only for identical requests."""
        parent = await lineage.identify(
            self.stores, thread_id=parent_thread_id, agent_id=parent_agent_id
        )
        child = agent_id, thread_id
        async with self.stores.thread_transactions(
            [child, parent] if parent else [child]
        ) as locked:
            receipt = await self.admit_message(
                locked[child],
                content,
                parent=locked[parent] if parent else None,
                parent_run_id=parent_run_id,
                parent_turn_id=parent_turn_id,
                parent_tool_call_id=parent_tool_call_id,
                parent_thread_id=parent_thread_id,
                tag=tag,
                key=key,
                require_new=require_new,
                sandbox_id=sandbox_id,
                sandbox_access=sandbox_access,
            )
        return await self.dispatch_message(receipt)

    async def child_report(
        self, agent_id: str, thread_id: str, event: RunCompletion
    ) -> reports.ChildReport:
        """Return the verified reply to a parent, or the reason it must not be sent."""
        parent = agent_id, thread_id
        child = event.agent_id, event.thread_id
        async with self.stores.thread_transactions([parent, child]) as group:
            return await reports.inspect(group[parent], group[child], event)

    async def report_child(
        self, agent_id: str, thread_id: str, event: RunCompletion, content: str, *, tag: str
    ) -> reports.ReportState:
        """Record one report. Retry a lost wake through the durable inbox."""
        parent = agent_id, thread_id
        child = event.agent_id, event.thread_id
        async with self.stores.thread_transactions([parent, child]) as group:
            tx = group[parent]
            thread = await tx.threads.get(*parent)
            settings = self._thread_input(*parent, None, thread.sandbox_id, thread.sandbox_access)
            state, wake = await reports.route(
                tx,
                group[child],
                event,
                content,
                tag,
                settings,
                scope=self._scope,
                workflow_id=self._workflow_id(*parent),
            )
        if wake:
            await self.dispatch_message(wake)
        return state

    async def delegate_message(
        self,
        ctx: CallContext,
        agent_id: str,
        thread_id: str,
        content: str | list[Block],
        *,
        opening: bool,
    ) -> MessageReceipt:
        """Admit one child request from an invoking tool and dispatch after commit."""
        try:
            receipt = await delegation.admit(
                self, ctx, agent_id, thread_id, content, opening=opening
            )
            return await self.dispatch_message(receipt)
        except Exception as exc:
            # Both commit and dispatch can lose their reply. Return only a matching
            # durable operation. The worker can redrive an unacknowledged wake.
            try:
                saved = await delegation.admit(
                    self, ctx, agent_id, thread_id, content, opening=opening, recover=True
                )
            except Exception:
                raise exc from None
            logger.warning("Recovering accepted delegation %s", saved.request_id, exc_info=True)
            return saved

    async def admit_message(
        self,
        tx: LockedThread,
        content: str | list[Block],
        *,
        parent_thread_id: str | None = None,
        parent: LockedThread | None = None,
        activate_note: bool = False,
        parent_run_id: str | None = None,
        parent_turn_id: str | None = None,
        parent_tool_call_id: str | None = None,
        tag: str | None = None,
        key: str | None = None,
        require_new: bool = False,
        sandbox_id: str | None = None,
        sandbox_access: SandboxAccess | None = None,
    ) -> MessageReceipt:
        """Stage an input with application writes. Dispatch only after leaving the transaction."""
        settings = self._thread_input(
            tx.agent_id, tx.thread_id, parent_thread_id, sandbox_id, sandbox_access
        )
        message = _inbound(content, tag, key)
        if activate_note:
            message = replace(message, source=notes.SOURCE)
        workflow_id = self._workflow_id(tx.agent_id, tx.thread_id)
        await addresses.require_route(
            tx,
            workflow_id,
            self._legacy_workflow_id(tx.agent_id, tx.thread_id),
            self._scope,
        )
        receipt, created = await lineage.admit(
            tx,
            settings,
            message,
            scope=self._scope,
            workflow_id=workflow_id,
            parent=parent,
            parent_workflows=(
                self._workflow_id(parent.agent_id, parent.thread_id),
                self._legacy_workflow_id(parent.agent_id, parent.thread_id),
            )
            if parent
            else (),
            run_id=parent_run_id,
            turn_id=parent_turn_id,
            tool_call_id=parent_tool_call_id,
        )
        if require_new and not created:
            raise admission.MessageAlreadyAccepted(receipt)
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
        parent_agent_id: str | None = None,
        parent_run_id: str | None = None,
        parent_turn_id: str | None = None,
        parent_tool_call_id: str | None = None,
        tag: str | None = None,
        sandbox_id: str | None = None,
        sandbox_access: SandboxAccess | None = None,
    ) -> None:
        """Start a child once. Retries only dispatch the original brief, even after close."""
        parent = await lineage.identify(
            self.stores, thread_id=parent_thread_id, agent_id=parent_agent_id
        )
        child = agent_id, thread_id
        async with self.stores.thread_transactions(
            [child, parent] if parent else [child]
        ) as locked:
            tx = locked[child]
            marker = await tx.receipts.get("spawn", "first")
            if marker is not None:
                request_id = str(marker.data["request_id"])
                receipt = await admission.lookup(tx, request_id)
                if receipt is None:
                    raise ValueError("missing spawn receipt")
            else:
                thread = await tx.threads.get(*child)
                if (
                    thread.active_run_id is not None
                    or await tx.receipts.get("owner", "current")
                    or await tx.receipts.get("sequence", "inbox")
                    or await tx.runs.latest_id(*child) is not None
                ):
                    return
                receipt = await self.admit_message(
                    tx,
                    content,
                    parent=locked[parent] if parent else None,
                    parent_thread_id=parent_thread_id,
                    parent_run_id=parent_run_id,
                    parent_turn_id=parent_turn_id,
                    parent_tool_call_id=parent_tool_call_id,
                    tag=tag,
                    sandbox_id=sandbox_id,
                    sandbox_access=sandbox_access,
                )
                await tx.receipts.put(
                    Receipt("spawn", "first", {"request_id": receipt.request_id})
                )
        await self.dispatch_message(receipt)

    def _thread_input(
        self,
        agent_id: str,
        thread_id: str,
        parent_thread_id: str | None,
        sandbox_id: str | None,
        sandbox_access: SandboxAccess | None,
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
        handle = await waiting_workflow(
            self.stores,
            self.client,
            agent_id,
            thread_id,
            tool_call_id,
            workflow_id=self._workflow_id(agent_id, thread_id),
            legacy_id=self._legacy_workflow_id(agent_id, thread_id),
            scope=self._scope,
        )
        if handle is None:
            return
        await handle.signal(
            AgentThreadWorkflow.resolve_tool,
            DeferredToolResolution(
                tool_call_id=tool_call_id,
                approved=approved,
                answer=answer,
                payload=payload or {},
            ),
        )

    async def observe_thread(self, agent_id: str, thread_id: str) -> tuple[int, ThreadSnapshot]:
        """Return a versioned snapshot for projecting status to another store."""
        try:
            await self.stores.threads.get(agent_id, thread_id)
        except KeyError:
            raise ThreadNotFoundError(thread_id) from None
        async with self.stores.thread_transaction(agent_id, thread_id) as tx:
            return await observe(tx)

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
                legacy_id=self._legacy_workflow_id(agent_id, thread_id),
                scope=self._scope,
            )
            target, claimed = await stops.claim(tx, target.operation_id, scope=self._scope)
        return await self._finish_stop(claimed) if claimed else target

    async def _finish_stop(self, delivery: stops.Delivery) -> CancellationReceipt:
        target = delivery.target
        agent_id, thread_id = target.agent_id, target.thread_id
        result, closed = await deliver(self.stores, self.client, delivery)
        if result.acknowledged and not result.terminal:
            async with self.stores.thread_transaction(agent_id, thread_id) as tx:
                matched = await stops.owns(tx, result)
                if (
                    not matched
                    and closed
                    and result.run_id
                    and await stops.needs_close_proof(tx, result)
                ):
                    released = await resources.reached_cleanup(tx, result.run_id)
                    await stops.acknowledge(tx, result.run_id, cleanup=released)
                    return await stops.lookup(tx, result.operation_id) or result
            if matched:
                owner = ApplyThreadCancellationInput(agent_id, thread_id, result.run_id)
                complete = await self._cancel_descendants(owner)
                if closed:
                    await ThreadActivities(self._context).release_resources(
                        owner,
                        descendants=complete,
                    )
                async with self.stores.thread_transaction(agent_id, thread_id) as tx:
                    await stops.acknowledge(tx, result.run_id, descendants=complete)
                    return await stops.lookup(tx, result.operation_id) or result
        return result

    async def _cancel_descendants(self, owner: ApplyThreadCancellationInput) -> bool:
        return await descendants.walk(
            self.stores,
            owner,
            scope=self._scope,
            workflow_id=self._workflow_id,
            legacy_id=self._legacy_workflow_id,
            cancel=self._stop_child,
        )

    async def _stop_child(self, delivery: stops.Delivery) -> None:
        result, closed = await deliver(self.stores, self.client, delivery)
        if closed and result.acknowledged and not result.terminal:
            await ThreadActivities(self._context).release_resources(
                ApplyThreadCancellationInput(result.agent_id, result.thread_id, result.run_id),
                descendants=None,
            )

    async def _cancel_children(self, thread_id: str) -> None:
        """Adapter for older activity contexts that supply only the thread name."""
        candidates = await self.stores.threads.list_named(thread_id)
        if len(candidates) != 1:
            raise lineage.LineageConflict("ambiguous parent for legacy cleanup")
        [parent] = candidates
        async with self.stores.thread_transaction(parent.agent_id, thread_id) as tx:
            owner = await descendants.observe(tx, await tx.threads.get(parent.agent_id, thread_id))
        await self._cancel_descendants(
            ApplyThreadCancellationInput(parent.agent_id, thread_id, owner.run_id)
        )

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
        content=BLOCKS.dump_python(BLOCKS.validate_python(content), mode="json")
        if isinstance(content, list)
        else content,
        tag=tag,
        key=key,
    )
