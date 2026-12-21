"""One Temporal runtime: commands, queries, and activity hosting."""

from __future__ import annotations

import asyncio
import logging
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
import actant.runtime.drains as drains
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
from actant.tools.admission import ToolResolution
from actant.tools.base import CallContext
import actant.runtime.lineage as lineage
import actant.runtime.resources as resources
import actant.runtime.recovery as recovery
from actant.runtime.admission import MessageReceipt
from actant.runtime.dispatch import recover_wake, wake
from actant.runtime.dispatch import RETRY_AFTER as WAKE_RETRY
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
        self._worker_exited: asyncio.Future[None] | None = None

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
            exited = self._worker_exited = asyncio.get_running_loop().create_future()
            pollers = asyncio.create_task(self._recover_pending())
            try:
                await self._worker.run()
            finally:
                # Validation can fail or be cancelled before the SDK installs
                # its shutdown handler. Wake waiters for this worker only.
                exited.set_result(None)
                pollers.cancel()
                await asyncio.gather(pollers, return_exceptions=True)
        finally:
            self._worker = None
            self._worker_exited = None
            self._running = False

    @property
    def _scope(self) -> str:
        namespace = getattr(self.client, "namespace", None)
        return addresses.delivery_scope(
            namespace if isinstance(namespace, str) else self.config.namespace,
            self.config.task_queue,
        )

    def _scans(self) -> dict[str, recovery.Scan]:
        return {
            "inbox": self._wake_pending,
            "completion": self._notify_pending,
            stops.CANCELLATION_NOTICE: self._notify_confirmations,
            "stop": self._stop_pending,
            "retirement": self._retire_pending,
            "owner": self._check_owners,
        }

    async def _recover_pending(self) -> None:
        await recovery.poll(self._scans())

    async def reconcile_pending(self, *, limit: int = 32) -> int:
        """Check due work on this namespace and task queue. Never hold a lock across delivery."""
        return await recovery.once(self._scans(), limit)

    async def _check_owners(self, limit: recovery.Limit) -> int:
        scope = self._scope

        async def check(item: Due, before: float) -> bool:
            return await abandoned.check(
                self.stores, self.client, item, scope=scope, due_by=before
            )

        return await recovery.sweep(
            self.stores, "owner", scope, limit, check, timeout=20, delay=CHECK_INTERVAL
        )

    async def _notify_confirmations(self, limit: recovery.Limit) -> int:
        handler = self.cancellation_handler
        if handler is None:
            return 0
        scope = self._scope
        timeout = self.config.activity_timeouts.tool_s

        async def confirm(item: Due, before: float) -> bool:
            return await stops.notify(
                self.stores, item, handler, scope=scope, due_by=before, lease=timeout + 5
            )

        return await recovery.sweep(
            self.stores, stops.CANCELLATION_NOTICE, scope, limit, confirm, timeout=timeout
        )

    async def _retire_pending(self, limit: recovery.Limit) -> int:
        scope = self._scope

        async def retire(item: Due, before: float) -> bool:
            return await resources.retire(
                self.stores, self._context.sandboxes, item, scope=scope, due_by=before
            )

        return await recovery.sweep(
            self.stores,
            "retirement",
            scope,
            limit,
            retire,
            timeout=self.config.activity_timeouts.tool_s,
        )

    async def _stop_pending(self, limit: recovery.Limit) -> int:
        scope = self._scope

        async def stop(item: Due, before: float) -> bool:
            async with self.stores.thread_transaction(item.agent_id, item.thread_id) as tx:
                _, claimed = await stops.claim(tx, item.key, scope=scope, due_by=before)
            if claimed is None:
                return False
            await self._finish_stop(claimed)
            return True

        return await recovery.sweep(self.stores, "stop", scope, limit, stop, timeout=20)

    async def _wake_pending(self, limit: recovery.Limit) -> int:
        scope = self._scope

        async def dispatch(item: Due, before: float) -> bool:
            return await recover_wake(
                self.stores,
                self.client,
                item,
                scope=scope,
                queue=self.config.task_queue,
                workflow_id=self._workflow_id(item.agent_id, item.thread_id),
                due_by=before,
            )

        return await recovery.sweep(
            self.stores, "inbox", scope, limit, dispatch, timeout=20, delay=WAKE_RETRY
        )

    async def _notify_pending(self, limit: recovery.Limit) -> int:
        if self._context.run_completion_handler is None:
            return 0
        runs = RunActivities(self._context)
        scope = self._scope

        async def notify(item: Due, before: float) -> bool:
            return await runs.deliver_completion(
                item.agent_id,
                item.thread_id,
                item.key,
                scope=scope,
                due_by=before,
                delivery_timeout=self.config.activity_timeouts.tool_s,
            )

        return await recovery.sweep(
            self.stores,
            "completion",
            scope,
            limit,
            notify,
            timeout=self.config.activity_timeouts.tool_s,
        )

    async def shutdown(self) -> None:
        """Stop polling and await activity shutdown; does not drain whole workflows.

        In-flight activities receive the configured grace period before cancellation.
        Both this call and run_worker return after worker shutdown completes.
        Calling without an active worker is harmless.
        """
        worker, exited = self._worker, self._worker_exited
        if worker is None or exited is None or exited.done():
            return
        shutdown = asyncio.create_task(worker.shutdown())
        try:
            await asyncio.wait((shutdown, exited), return_when=asyncio.FIRST_COMPLETED)
            if shutdown.done():
                shutdown.result()
        finally:
            # Never cancel the shared exit signal or another caller's waiter.
            shutdown.cancel()
            await asyncio.gather(shutdown, return_exceptions=True)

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
            logger.warning("actant.delegation.recovered error=%s", type(exc).__name__)
            return saved

    async def stop_delegation(
        self, ctx: CallContext, agent_id: str, thread_id: str
    ) -> stops.CancellationState:
        """Stop the child's current work on behalf of a live supervising tool.

        A retry can only redeliver its original selection. Confirmation also
        requires quiescence at that selection, including resource cleanup.
        """
        source = ctx.agent_id, ctx.thread_id
        target = agent_id, thread_id
        async with self.stores.thread_transactions([source, target]) as group:
            key = await delegation.stage_stop(
                self,
                group[source],
                group[target],
                ctx,
                scope=self._scope,
                workflows=(self._workflow_id(*source), self._legacy_workflow_id(*source)),
            )
        targets = await self.dispatch_thread_stop(*target, operation_id=key)
        async with self.stores.thread_transaction(*target) as tx:
            if await drains.thread_drained(tx, operation_id=key):
                return (
                    stops.CancellationState.CONFIRMED
                    if any(
                        item.state != stops.CancellationState.ALREADY_FINISHED for item in targets
                    )
                    else stops.CancellationState.ALREADY_FINISHED
                )
        for receipt in targets:
            if not receipt.terminal:
                return receipt.state
        return stops.CancellationState.UNRESOLVED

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
        workflow_id = self._workflow_id(receipt.agent_id, receipt.thread_id)
        if receipt.workflow_id != workflow_id:
            raise ValueError("message belongs to another runtime route")
        return await wake(
            self.stores,
            self.client,
            Due(receipt.agent_id, receipt.thread_id, receipt.request_id),
            scope=self._scope,
            queue=self.config.task_queue,
            workflow_id=workflow_id,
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
            row = await tx.receipts.get("inbox", request_id)
            if row is None:
                return None
            receipt = admission.subject(tx, row)
            if (row.scope, receipt.workflow_id) != (
                self._scope,
                self._workflow_id(agent_id, thread_id),
            ):
                raise ValueError("message belongs to another runtime")
            return receipt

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
        checked = ToolResolution(approved, answer, {} if payload is None else payload).checked()
        await handle.signal(
            AgentThreadWorkflow.resolve_tool,
            DeferredToolResolution(
                tool_call_id=tool_call_id,
                approved=checked.approved,
                answer=checked.answer,
                payload=checked.payload,
            ),
        )

    async def observe_thread(self, agent_id: str, thread_id: str) -> tuple[int, ThreadSnapshot]:
        """Return a versioned snapshot for projecting status to another store."""
        try:
            await self.stores.threads.get(agent_id, thread_id)
        except KeyError:
            raise ThreadNotFoundError(thread_id) from None
        async with self.stores.thread_transaction(agent_id, thread_id) as tx:
            return await self.observe_locked(tx)

    async def observe_locked(self, tx: LockedThread) -> tuple[int, ThreadSnapshot]:
        """Stage a projection revision alongside admission in the same transaction."""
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
            return await stops.routed(
                tx,
                operation_id,
                workflow_id=self._workflow_id(agent_id, thread_id),
                legacy_id=self._legacy_workflow_id(agent_id, thread_id),
                scope=self._scope,
            )

    async def stage_thread_stop(
        self, tx: LockedThread, *, operation_id: str
    ) -> tuple[CancellationReceipt, ...]:
        """Select all current work under the caller's lock, including unclaimed messages.

        Persist the application fence against later admissions in this transaction.
        Leave on any error. Retrying the same ID never extends its selection.
        """
        return await drains.stage(
            tx,
            operation_id,
            workflow=self._workflow_id(tx.agent_id, tx.thread_id),
            legacy=self._legacy_workflow_id(tx.agent_id, tx.thread_id),
            scope=self._scope,
        )

    async def dispatch_thread_stop(
        self, agent_id: str, thread_id: str, *, operation_id: str
    ) -> tuple[CancellationReceipt, ...]:
        """Attempt delivery of the original selection after commit, even after a lost reply."""
        async with self.stores.thread_transaction(agent_id, thread_id) as tx:
            batch = await drains.read(tx, operation_id)
            if batch is None:
                raise KeyError(operation_id)
            drains.require_route(batch, self._workflow_id(agent_id, thread_id), self._scope)
            targets = await drains.targets(tx, batch)
            if batch.active is None:
                return targets
            current, claimed = await stops.claim(tx, batch.active, scope=self._scope)
        if claimed:
            current = await self._finish_stop(claimed)
        return (current, *targets[1:])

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
        return await self.cancel_known_thread(
            agent_id,
            thread_id,
            operation_id=uuid4().hex if operation_id is None else operation_id,
            request_id=request_id,
        )

    async def cancel_known_thread(
        self, agent_id: str, thread_id: str, *, operation_id: str, request_id: str | None = None
    ) -> CancellationReceipt:
        """Select work on an application-owned thread, even before its first submission.

        The caller must establish the thread's existence and authorize control first.
        An empty selection stays unresolved on retry. No subsequent input is targeted.
        """
        async with self.stores.thread_transaction(agent_id, thread_id) as tx:
            target = await stops.select(
                tx,
                operation_id=operation_id,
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
