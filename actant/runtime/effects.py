"""Authorize one tool attempt, including callbacks that execute on human approval."""

from __future__ import annotations

import json
from dataclasses import dataclass, replace
from enum import StrEnum
from uuid import uuid4

from pydantic import TypeAdapter

from actant.runtime.admission import operation_id as scoped_id
from actant.runtime.interfaces.receipts import Receipt
from actant.runtime.interfaces.stores import LockedThread, RuntimeStores
from actant.runtime.temporal.generations import generation, latest_run_id
from actant.runtime.temporal.ownership import worker_owns_run
from actant.runtime.tool_grants import offered
from actant.runtime.types.threads import RunStatus, ThreadStatus
from actant.tools.base import ToolResult
from actant.tools.calls import ToolCallRecord, ToolCallStatus


class EffectState(StrEnum):
    PREPARING = "preparing"
    INVOKING = "invoking"
    COMPLETED = "completed"
    FAILED = "failed"
    UNRESOLVED = "unresolved"
    RECONCILED = "reconciled"


@dataclass(frozen=True)
class ToolEffect:
    operation_id: str
    run_id: str
    call_id: str
    expected: ToolCallStatus
    attempt: int
    retry_safe: bool
    token: str
    state: EffectState = EffectState.PREPARING
    decision_id: str | None = None
    applied: bool | None = None
    evidence: str | None = None


_EFFECT = TypeAdapter(ToolEffect)


def operation_id(record: ToolCallRecord) -> str:
    key = json.dumps(["tool", record.run_id, record.turn_id, record.id], separators=(",", ":"))
    return scoped_id(record.agent_id, record.thread_id, key)


async def lookup(tx: LockedThread, call_id: str) -> ToolEffect | None:
    row = await tx.receipts.get("effect", call_id)
    return _EFFECT.validate_python(row.data) if row else None


async def unresolved(tx: LockedThread, run_id: str) -> tuple[str, ...]:
    rows = await tx.receipts.ordered("effect", state=EffectState.UNRESOLVED)
    return tuple(row.key for row in rows if row.data["run_id"] == run_id)


async def record_verdict(
    tx: LockedThread,
    call_id: str,
    *,
    operation_id: str,
    applied: bool,
    evidence: str,
) -> ToolEffect:
    """Store one externally verified outcome without changing the original transcript."""
    if type(applied) is not bool or not evidence.strip() or len(evidence.encode()) > 512:
        raise ValueError("expected a boolean verdict and a short external evidence reference")
    current = await lookup(tx, call_id)
    if not current or current.operation_id != operation_id:
        raise KeyError(call_id)
    if current.state == EffectState.RECONCILED:
        if current.applied == applied and current.evidence == evidence:
            return current
        raise ValueError("a different external verdict has already been recorded")
    if current.state != EffectState.UNRESOLVED:
        raise ValueError("only unresolved tool effects can be reconciled")
    return await _store(
        tx, replace(current, state=EffectState.RECONCILED, applied=applied, evidence=evidence)
    )


async def interrupt(tx: LockedThread, record: ToolCallRecord) -> ToolEffect | None:
    """Retire setup. Preserve an external effect that may outlive this worker."""
    effect = await lookup(tx, record.id)
    if effect is None:
        if record.status not in (ToolCallStatus.RUNNING, ToolCallStatus.WAITING):
            return None
        if await generation(tx, record.run_id):
            return None  # this version records invocation before calling the tool
        # A legacy worker could already be executing with no claim at all.
        effect = ToolEffect(
            operation_id(record),
            record.run_id,
            record.id,
            record.status,
            0,
            False,
            uuid4().hex,
            EffectState.INVOKING,
        )
    if effect.run_id != record.run_id:
        raise ValueError("tool effect belongs to another run")
    if effect.state == EffectState.PREPARING:
        await _store(tx, replace(effect, state=EffectState.FAILED))
    if effect.state == EffectState.INVOKING:
        return await _store(tx, replace(effect, state=EffectState.UNRESOLVED))
    return None


async def _store(tx: LockedThread, effect: ToolEffect) -> ToolEffect:
    await tx.receipts.put(
        Receipt(
            "effect",
            effect.call_id,
            _EFFECT.dump_python(effect, mode="json"),
            state=effect.state,
            position=effect.attempt,
        )
    )
    return effect


async def writable(
    tx: LockedThread, record: ToolCallRecord, expected: ToolCallStatus, *, settling: bool = False
) -> bool:
    """A selected stop blocks new work while an invocation can still attest its result."""
    if (record.agent_id, record.thread_id) != (tx.agent_id, tx.thread_id):
        return False
    thread = await tx.threads.get(tx.agent_id, tx.thread_id)
    if (
        thread.status != ThreadStatus.ACTIVE
        or thread.active_run_id != record.run_id
        or await latest_run_id(tx, thread) != record.run_id
        or not await worker_owns_run(tx, record.run_id)
        or (not settling and await tx.receipts.get("closing", record.run_id) is not None)
    ):
        return False
    try:
        run = await tx.runs.get(record.run_id)
        current = await tx.tool_calls.get(record.id)
    except KeyError:
        return False
    return (
        run.status == RunStatus.ACTIVE
        and (run.agent_id, run.thread_id) == (tx.agent_id, tx.thread_id)
        and current.status == expected
        and current == record
    )


async def claim(
    stores: RuntimeStores,
    record: ToolCallRecord,
    *,
    expected: ToolCallStatus,
    attempt: int,
    retry_safe: bool,
    interrupted: str,
    decision_id: str | None = None,
) -> ToolEffect | None:
    """A later attempt may take over setup. Invocation needs an explicit retry contract."""
    async with stores.thread_transaction(record.agent_id, record.thread_id) as tx:
        if not await writable(tx, record, expected):
            return None
        previous = await lookup(tx, record.id)
        if previous and (
            previous.run_id != record.run_id
            or previous.expected != expected
            or previous.decision_id != decision_id
            or attempt <= previous.attempt
            or previous.state not in (EffectState.PREPARING, EffectState.INVOKING)
        ):
            return None
        effect = ToolEffect(
            operation_id(record),
            record.run_id,
            record.id,
            expected,
            attempt,
            retry_safe,
            uuid4().hex,
            decision_id=decision_id,
        )
        unknown = previous is None and attempt > 1 and not retry_safe
        if previous and previous.state == EffectState.INVOKING:
            unknown = not (previous.retry_safe and retry_safe)
        if unknown:
            result = ToolResult.fail(
                interrupted, operation_id=effect.operation_id, effect="unresolved"
            )
            result.tool_call_id = record.id
            if await tx.tool_calls.update_status(
                record.id, ToolCallStatus.FAILED, result=result.to_dict()
            ):
                await _store(tx, replace(previous or effect, state=EffectState.UNRESOLVED))
            return None
        return await _store(tx, effect)


async def begin(
    stores: RuntimeStores, record: ToolCallRecord, effect: ToolEffect
) -> ToolEffect | None:
    """The final authorization after resolver, sandbox and builder awaits."""
    async with stores.thread_transaction(record.agent_id, record.thread_id) as tx:
        if (
            effect.state != EffectState.PREPARING
            or await lookup(tx, record.id) != effect
            or not await writable(tx, record, effect.expected)
            or not await offered(tx, record)
        ):
            return None
        return await _store(tx, replace(effect, state=EffectState.INVOKING))


async def owns_invocation(
    stores: RuntimeStores, record: ToolCallRecord, effect: ToolEffect
) -> bool:
    """Check the attempt again before publishing a deliverable after a slow read."""
    async with stores.thread_transaction(record.agent_id, record.thread_id) as tx:
        return (
            effect.state == EffectState.INVOKING
            and await lookup(tx, record.id) == effect
            and await writable(tx, record, effect.expected)
        )


async def finish(
    stores: RuntimeStores,
    record: ToolCallRecord,
    effect: ToolEffect,
    result: ToolResult,
    *,
    uncertain: bool = False,
) -> bool:
    """Publish the call result and effect disposition as one decision."""
    async with stores.thread_transaction(record.agent_id, record.thread_id) as tx:
        if await lookup(tx, record.id) != effect or not await writable(
            tx, record, effect.expected, settling=effect.state == EffectState.INVOKING
        ):
            return False
        if effect.state != EffectState.INVOKING and (
            effect.state != EffectState.PREPARING or result.is_success()
        ):
            return False
        status = ToolCallStatus.COMPLETED if result.is_success() else ToolCallStatus.FAILED
        result.tool_call_id = record.id
        state = EffectState.COMPLETED if result.is_success() else EffectState.FAILED
        if uncertain:
            state = EffectState.UNRESOLVED
            result.metadata.update(operation_id=effect.operation_id, effect=state.value)
        finish_call = (
            tx.tool_calls.finish_waiting
            if effect.expected == ToolCallStatus.WAITING
            else tx.tool_calls.update_status
        )
        if not await finish_call(record.id, status, result=result.to_dict()):
            return False
        await _store(tx, replace(effect, state=state))
        return True
