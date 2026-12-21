"""Authorize one tool attempt, including callbacks that execute on human approval."""

from __future__ import annotations

import json
from dataclasses import dataclass, replace
from enum import StrEnum
from uuid import uuid4

from pydantic import StrictBool, StrictInt, TypeAdapter

from actant.runtime.admission import operation_id as scoped_id
from actant.runtime.evidence import require_reference
from actant.runtime.interfaces.receipts import Receipt
from actant.runtime.interfaces.stores import LockedThread, RuntimeStores
from actant.runtime.temporal.binding import retried_host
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
class SaveIntent:
    """A sink may have accepted these bytes even when its response was lost."""

    name: str
    size: StrictInt
    mime: str
    digest: str


@dataclass(frozen=True)
class ToolEffect:
    operation_id: str
    run_id: str
    call_id: str
    expected: ToolCallStatus
    attempt: StrictInt
    retry_safe: StrictBool
    token: str
    state: EffectState = EffectState.PREPARING
    decision_id: str | None = None
    applied: StrictBool | None = None
    evidence: str | None = None
    turn_id: str | None = None
    # A replacement can fail during setup while an older invocation is still live.
    prior_invocation: StrictBool = False
    # None means an earlier worker could already have published without a receipt.
    publication: tuple[SaveIntent, ...] | None = None


_EFFECT = TypeAdapter(ToolEffect)


def _operation(agent: str, thread: str, run: str, turn: str, call: str) -> str:
    key = json.dumps(["tool", run, turn, call], separators=(",", ":"))
    return scoped_id(agent, thread, key)


def operation_id(record: ToolCallRecord) -> str:
    return _operation(record.agent_id, record.thread_id, record.run_id, record.turn_id, record.id)


def _valid_attempt(
    expected: ToolCallStatus,
    attempt: int,
    retry_safe: bool,
    decision_id: str | None,
    *,
    retired: bool = False,
) -> bool:
    return (
        type(attempt) is int
        # Only an interrupted legacy invocation has no attempt number.
        and (0 < attempt < 2**63 or (retired and attempt == 0 and not retry_safe))
        and type(retry_safe) is bool
        and expected in (ToolCallStatus.RUNNING, ToolCallStatus.WAITING)
        and not (expected == ToolCallStatus.WAITING and retry_safe)
        and (
            decision_id is None
            or (
                expected == ToolCallStatus.WAITING
                and type(decision_id) is str
                and len(decision_id) == 64
                and all(c in "0123456789abcdef" for c in decision_id)
            )
        )
    )


def _decode(tx: LockedThread, row: Receipt) -> ToolEffect:
    try:
        effect = _EFFECT.validate_python(row.data)
    except ValueError:
        raise ValueError("malformed tool effect receipt") from None
    if (
        row.key != effect.call_id
        or row.state != effect.state
        or row.position != effect.attempt
        or not effect.token
        or not _valid_attempt(
            effect.expected,
            effect.attempt,
            effect.retry_safe,
            effect.decision_id,
            retired=effect.state in (EffectState.UNRESOLVED, EffectState.RECONCILED),
        )
        or (
            effect.turn_id is not None
            and effect.operation_id
            != _operation(tx.agent_id, tx.thread_id, effect.run_id, effect.turn_id, effect.call_id)
        )
    ):
        raise ValueError("inconsistent tool effect identity")
    if effect.publication and (
        effect.retry_safe
        or effect.state in (EffectState.PREPARING, EffectState.FAILED)
        or len({i.name for i in effect.publication}) != len(effect.publication)
    ):
        raise ValueError("inconsistent publication receipt")
    if "publication" not in row.data and effect.state == EffectState.INVOKING:
        # A pre-upgrade worker could be inside an arbitrary sink.
        effect = replace(effect, retry_safe=False)
    if effect.state == EffectState.RECONCILED:
        if effect.applied is None or effect.evidence is None:
            raise ValueError("missing external verdict")
        require_reference(effect.evidence)
    elif effect.applied is not None or effect.evidence is not None:
        raise ValueError("unexpected external verdict")
    if (
        "prior_invocation" not in row.data
        and effect.attempt > 1
        and effect.state in (EffectState.PREPARING, EffectState.INVOKING)
    ):
        # An old retry receipt did not preserve this distinction.
        return replace(effect, prior_invocation=True)
    return effect


async def lookup(tx: LockedThread, call_id: str) -> ToolEffect | None:
    row = await tx.receipts.get("effect", call_id)
    return _decode(tx, row) if row else None


async def unresolved(
    tx: LockedThread, run_id: str, *, reported: set[str] | None = None
) -> tuple[str, ...]:
    """A missing claim is never evidence that the provider settled the operation."""
    rows = await tx.receipts.ordered("effect", state=EffectState.UNRESOLVED)
    pending = {row.key for row in rows if row.data["run_id"] == run_id}
    index = await tx.receipts.get("effect_review", run_id)
    obligations = index.data if index else {}
    for key in (set(obligations) | (reported or set())) - pending:
        effect = await lookup(tx, key)
        if (
            effect is None
            or effect.run_id != run_id
            or effect.state != EffectState.RECONCILED
            or (key in obligations and obligations[key] != effect.operation_id)
        ):
            pending.add(key)
    return tuple(sorted(pending))


async def record_verdict(
    tx: LockedThread,
    call_id: str,
    *,
    operation_id: str,
    applied: bool,
    evidence: str,
) -> ToolEffect:
    """Store one externally verified outcome without changing the original transcript."""
    require_reference(evidence)
    if type(applied) is not bool:
        raise ValueError("expected a boolean verdict")
    current = await lookup(tx, call_id)
    if not current or current.operation_id != operation_id:
        raise KeyError(call_id)
    # Earlier receipts omitted the turn. They need the original call to
    # reconstruct the operation key, including this exact agent and thread.
    try:
        call = await tx.tool_calls.get(call_id)
    except KeyError:
        if current.turn_id is None:
            raise ValueError("cannot verify a legacy effect without the original call") from None
    else:
        if (call.agent_id, call.thread_id, call.run_id, call.id) != (
            tx.agent_id,
            tx.thread_id,
            current.run_id,
            call_id,
        ) or _operation(
            tx.agent_id, tx.thread_id, current.run_id, call.turn_id, call_id
        ) != current.operation_id:
            raise ValueError("effect does not describe the recorded call")
        if current.turn_id is None and current.state == EffectState.UNRESOLVED:
            current = replace(current, turn_id=call.turn_id)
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
            turn_id=record.turn_id,
        )
    if effect.run_id != record.run_id:
        raise ValueError("tool effect belongs to another run")
    return await _retire(tx, effect)


async def open_attempts(tx: LockedThread, run_id: str) -> list[ToolEffect]:
    """The call projection can be absent or look terminal during interrupted recovery."""
    attempts = []
    for state in (EffectState.PREPARING, EffectState.INVOKING):
        for row in await tx.receipts.ordered("effect", state=state):
            if row.data.get("run_id") == run_id:
                attempts.append(_decode(tx, row))
    return attempts


async def retire_open(tx: LockedThread, run_id: str) -> dict[str, ToolEffect]:
    unknown = {}
    for effect in await open_attempts(tx, run_id):
        if result := await _retire(tx, effect):
            unknown[result.call_id] = result
    return unknown


async def _retire(tx: LockedThread, effect: ToolEffect) -> ToolEffect | None:
    if effect.state == EffectState.PREPARING and not effect.prior_invocation:
        await _store(tx, replace(effect, state=EffectState.FAILED))
        return None
    if effect.state == EffectState.UNRESOLVED:
        return effect
    if effect.state in (EffectState.PREPARING, EffectState.INVOKING):
        return await _store(tx, replace(effect, state=EffectState.UNRESOLVED))
    return None


async def _store(tx: LockedThread, effect: ToolEffect) -> ToolEffect:
    if effect.state == EffectState.UNRESOLVED:
        # Keep the operation even after a projection is pruned. Reconciliation
        # is the only disposition that satisfies this independent obligation.
        index = await tx.receipts.get("effect_review", effect.run_id)
        obligations = dict(index.data) if index else {}
        if obligations.setdefault(effect.call_id, effect.operation_id) != effect.operation_id:
            raise ValueError("contradictory operation requiring review")
        await tx.receipts.put(Receipt("effect_review", effect.run_id, obligations))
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
        or not await worker_owns_run(tx, record.run_id, sandbox_for=None if settling else thread)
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
    if not _valid_attempt(expected, attempt, retry_safe, decision_id):
        raise ValueError("invalid tool attempt or resolution identity")
    async with stores.thread_transaction(record.agent_id, record.thread_id) as tx:
        if not await writable(tx, record, expected):
            return None
        previous = await lookup(tx, record.id)
        if previous and (
            previous.operation_id != operation_id(record)
            or previous.run_id != record.run_id
            or previous.expected != expected
            or previous.decision_id != decision_id
            or attempt <= previous.attempt
            or previous.state not in (EffectState.PREPARING, EffectState.INVOKING)
        ):
            return None
        prior_invocation = (
            previous.state == EffectState.INVOKING or previous.prior_invocation
            if previous
            else attempt > 1
        )
        effect = ToolEffect(
            operation_id(record),
            record.run_id,
            record.id,
            expected,
            attempt,
            retry_safe,
            uuid4().hex,
            decision_id=decision_id,
            turn_id=record.turn_id,
            prior_invocation=prior_invocation,
            publication=previous.publication if previous else () if attempt == 1 else None,
        )
        if prior_invocation and (not retry_safe or (previous and not previous.retry_safe)):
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
            or await _current(tx, record, effect) is None
            or not await writable(tx, record, effect.expected)
            or not await offered(tx, record)
        ):
            return None
        return await _store(tx, replace(effect, state=EffectState.INVOKING))


async def _current(
    tx: LockedThread, record: ToolCallRecord, original: ToolEffect
) -> ToolEffect | None:
    """Only this invocation can have extended its publication record."""
    current = await lookup(tx, record.id)
    if current is None or original.operation_id != operation_id(record):
        return None
    if current.publication and original.publication == ():
        original = replace(original, retry_safe=False, publication=current.publication)
    return current if current == original else None


async def authorize_save(
    stores: RuntimeStores, record: ToolCallRecord, effect: ToolEffect, intent: SaveIntent
) -> bool:
    """Commit before dispatch. A tool's retry contract does not extend to its sink."""
    if retried_host():
        return False
    async with stores.thread_transaction(record.agent_id, record.thread_id) as tx:
        current = await _current(tx, record, effect)
        if (
            not current
            or current.state != EffectState.INVOKING
            or current.publication is None
            or any(item.name == intent.name for item in current.publication)
            or not await writable(tx, record, current.expected)
            or not await offered(tx, record)
        ):
            return False
        await _store(
            tx, replace(current, retry_safe=False, publication=(*current.publication, intent))
        )
        return True


async def owns_invocation(
    stores: RuntimeStores, record: ToolCallRecord, effect: ToolEffect
) -> bool:
    """Check the attempt again before publishing a deliverable after a slow read."""
    async with stores.thread_transaction(record.agent_id, record.thread_id) as tx:
        return (
            effect.state == EffectState.INVOKING
            and await _current(tx, record, effect) is not None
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
        current = await _current(tx, record, effect)
        if not current or not await writable(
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
        if uncertain or (
            (current.prior_invocation or current.publication) and not result.is_success()
        ):
            state = EffectState.UNRESOLVED
            result.metadata.update(operation_id=effect.operation_id, effect=state.value)
        finish_call = (
            tx.tool_calls.finish_waiting
            if effect.expected == ToolCallStatus.WAITING
            else tx.tool_calls.update_status
        )
        if not await finish_call(record.id, status, result=result.to_dict()):
            return False
        await _store(tx, replace(current, state=state))
        return True
