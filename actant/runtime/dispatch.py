"""Signal outside the transaction. Only a receiver claim consumes accepted work."""

from __future__ import annotations

import time
from dataclasses import dataclass, replace
from uuid import uuid4

from temporalio.client import Client, WorkflowExecutionStatus
from temporalio.common import WorkflowIDReusePolicy
from temporalio.exceptions import WorkflowAlreadyStartedError
from temporalio.service import RPCError, RPCStatusCode

from actant.runtime.admission import (
    Envelope,
    MessageReceipt,
    SubmissionState,
    decode,
    encode,
    pending_spawn,
)
from actant.runtime.interfaces.receipts import Due
from actant.runtime.interfaces.stores import RuntimeStores
from actant.runtime.temporal.types import SignalName, ThreadInput
from actant.runtime.temporal.workflow import AgentThreadWorkflow

RETRY_AFTER = 30.0


class DeliveryPending(RuntimeError):
    """Acceptance committed. The server acknowledgement could not be confirmed."""

    def __init__(self, receipt: MessageReceipt) -> None:
        self.receipt = receipt
        super().__init__(f"request {receipt.request_id} accepted, delivery pending")


async def _running(client: Client, receipt: MessageReceipt) -> bool:
    if not receipt.execution_id:
        return False
    handle = client.get_workflow_handle(receipt.workflow_id, run_id=receipt.execution_id)
    try:
        description = await handle.describe()
    except RPCError as error:
        if error.status == RPCStatusCode.NOT_FOUND:
            return False
        raise
    return description.status == WorkflowExecutionStatus.RUNNING


async def _spawn(client: Client, item: Envelope, queue: str) -> str | None:
    """Retain server-side duplicate rejection even if earlier store rows are gone."""
    opening = replace(item.settings, carry_inbox=[item.message])
    try:
        handle = await client.start_workflow(
            AgentThreadWorkflow.run,
            opening,
            id=item.receipt.workflow_id,
            task_queue=queue,
            id_reuse_policy=WorkflowIDReusePolicy.REJECT_DUPLICATE,
        )
    except WorkflowAlreadyStartedError as error:
        if not error.run_id:
            raise
        # A retry can be seeing its own lost acknowledgement. Verify the
        # original input before deciding that an unrelated start won.
        existing = client.get_workflow_handle(item.receipt.workflow_id, run_id=error.run_id)
        event = await anext(existing.fetch_history_events(page_size=1))
        start = event.workflow_execution_started_event_attributes
        if (
            start.workflow_type.name != AgentThreadWorkflow.__name__
            or start.task_queue.name != queue
        ):
            return None
        [settings] = await client.data_converter.decode(start.input.payloads, [ThreadInput])
        return error.run_id if settings == opening else None
    execution = handle.result_run_id or handle.run_id
    if not execution:
        raise RuntimeError("no execution ID in spawn acknowledgement")
    return execution


@dataclass(frozen=True)
class _Lease:
    item: Envelope
    token: str
    spawn: bool


async def _claim(
    stores: RuntimeStores,
    target: Due,
    scope: str,
    due_by: float | None,
    workflow_id: str,
) -> MessageReceipt | _Lease:
    """A scan does not establish ownership. Only the locked recheck can grant a send."""
    async with stores.thread_transaction(target.agent_id, target.thread_id) as tx:
        row = await tx.receipts.get("inbox", target.key)
        if row is None or row.scope != scope:
            raise KeyError(target.key)
        item = decode(tx, row)
        receipt = item.receipt
        if receipt.state != SubmissionState.ACCEPTED:
            return receipt
        if due_by is None:
            if receipt.execution_id or (
                row.data.get("sending") and (row.ready_at or 0) > time.time()
            ):
                return receipt
        elif row.ready_at is None or row.ready_at > due_by:
            return receipt
        head = await tx.receipts.get("sequence", "inbox")
        if not head or head.position < receipt.position:
            raise ValueError("missing inbox route")
        # Older cursors had only a position. Require the runtime's calculated
        # address there. Scanners sharing a queue can deliver another prefix
        # when the persisted cursor independently confirms its exact route.
        legacy = not head.data and not head.scope
        if (
            (legacy or due_by is None)
            and receipt.workflow_id != workflow_id
            or not legacy
            and (head.scope, head.data.get("workflow")) != (scope, receipt.workflow_id)
        ):
            raise ValueError("inconsistent inbox route")
        first = await pending_spawn(tx)
        if first and first.request_id != receipt.request_id:
            # A signal with start could defeat a pending duplicate rejection.
            raise DeliveryPending(receipt)
        token = uuid4().hex
        await tx.receipts.put(
            replace(row, data={**row.data, "sending": token}, ready_at=time.time() + RETRY_AFTER)
        )
        return _Lease(item, token, first is not None)


async def wake(
    stores: RuntimeStores,
    client: Client,
    target: Due,
    *,
    scope: str,
    queue: str,
    workflow_id: str,
) -> MessageReceipt:
    """A lost reply can be retried with the same ID, even on a new execution."""
    lease = await _claim(stores, target, scope, None, workflow_id)
    if isinstance(lease, MessageReceipt):
        return lease
    return await _send(stores, client, target, queue, lease)


async def recover_wake(
    stores: RuntimeStores,
    client: Client,
    target: Due,
    *,
    scope: str,
    queue: str,
    workflow_id: str,
    due_by: float,
) -> bool:
    """Only count a check or delivery made under this scanner's lease."""
    lease = await _claim(stores, target, scope, due_by, workflow_id)
    if isinstance(lease, MessageReceipt):
        return False
    await _send(stores, client, target, queue, lease)
    return True


async def _send(
    stores: RuntimeStores, client: Client, target: Due, queue: str, lease: _Lease
) -> MessageReceipt:
    item, token = lease.item, lease.token
    receipt = item.receipt
    execution = receipt.execution_id
    try:
        if lease.spawn and not execution:
            execution = await _spawn(client, item, queue)
            if execution is None:
                return await _settle(stores, target, token, None, duplicate=True)
        elif not await _running(client, receipt):
            handle = await client.start_workflow(
                AgentThreadWorkflow.run,
                item.settings,
                id=receipt.workflow_id,
                task_queue=queue,
                start_signal=SignalName.INBOUND,
                start_signal_args=[item.message],
            )
            execution = handle.result_run_id or handle.run_id
            if not execution:
                raise RuntimeError("no execution ID in workflow acknowledgement")
    except Exception as error:
        # A worker may already have taken it. Never overwrite that evidence.
        current = await _settle(stores, target, token, None, failed=True)
        if current.state != SubmissionState.ACCEPTED or (
            current.execution_id and current.execution_id != receipt.execution_id
        ):
            return current
        raise DeliveryPending(current) from error
    return await _settle(stores, target, token, execution)


async def _settle(
    stores: RuntimeStores,
    target: Due,
    token: str,
    execution_id: str | None,
    *,
    failed: bool = False,
    duplicate: bool = False,
) -> MessageReceipt:
    async with stores.thread_transaction(target.agent_id, target.thread_id) as tx:
        row = await tx.receipts.get("inbox", target.key)
        if row is None:
            raise KeyError(target.key)
        item = decode(tx, row)
        if row.data.get("sending") != token or row.state != SubmissionState.ACCEPTED:
            return item.receipt
        if duplicate:
            receipt = replace(
                item.receipt, state=SubmissionState.FAILED, reason="thread already started"
            )
            await tx.receipts.put(encode(replace(item, receipt=receipt), scope=row.scope))
            return receipt
        if not failed:
            item = replace(item, receipt=replace(item.receipt, execution_id=execution_id))
        await tx.receipts.put(encode(item, scope=row.scope, ready_at=time.time() + RETRY_AFTER))
        return item.receipt
