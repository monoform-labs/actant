"""Signal outside the transaction. Only a receiver claim consumes accepted work."""

from __future__ import annotations

import time
from dataclasses import replace
from uuid import uuid4

from temporalio.client import Client, WorkflowExecutionStatus
from temporalio.service import RPCError, RPCStatusCode

from actant.runtime.admission import MessageReceipt, SubmissionState, decode, encode
from actant.runtime.interfaces.receipts import Due
from actant.runtime.interfaces.stores import RuntimeStores
from actant.runtime.temporal.types import SignalName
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


async def wake(
    stores: RuntimeStores,
    client: Client,
    target: Due,
    *,
    scope: str,
    queue: str,
    due_by: float | None = None,
) -> MessageReceipt:
    """A lost reply can be retried with the same ID, even on a new execution."""
    async with stores.thread_transaction(target.agent_id, target.thread_id) as tx:
        row = await tx.receipts.get("inbox", target.key)
        if row is None or row.scope != scope:
            raise KeyError(target.key)
        item = decode(row)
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
        token = uuid4().hex
        await tx.receipts.put(
            replace(row, data={**row.data, "sending": token}, ready_at=time.time() + RETRY_AFTER)
        )

    execution = receipt.execution_id
    try:
        if not await _running(client, receipt):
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
        if current.state != SubmissionState.ACCEPTED:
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
) -> MessageReceipt:
    async with stores.thread_transaction(target.agent_id, target.thread_id) as tx:
        row = await tx.receipts.get("inbox", target.key)
        if row is None:
            raise KeyError(target.key)
        item = decode(row)
        if row.data.get("sending") != token or row.state != SubmissionState.ACCEPTED:
            return item.receipt
        if not failed:
            item = replace(item, receipt=replace(item.receipt, execution_id=execution_id))
        await tx.receipts.put(encode(item, scope=row.scope, ready_at=time.time() + RETRY_AFTER))
        return item.receipt
