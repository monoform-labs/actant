"""Choose once under the admission lock. A retry always names that same target."""

from __future__ import annotations

import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, replace
from enum import StrEnum
from uuid import uuid4

from pydantic import StrictBool, StrictInt, TypeAdapter, ValidationError

import actant.runtime.admission as admission
import actant.runtime.effects as effects
from actant.runtime.admission import SubmissionState
from actant.runtime.interfaces.receipts import Due, Receipt
from actant.runtime.interfaces.stores import LockedThread, RuntimeStores
from actant.runtime.notifications import claim_delivery, publish_claim, verified_completion
import actant.runtime.temporal.generations as generations
from actant.runtime.types.threads import ThreadStatus


class CancellationState(StrEnum):
    REQUESTED = "requested"
    ACCEPTED = "accepted"
    CONFIRMED = "confirmed"
    ALREADY_FINISHED = "already_finished"
    UNRESOLVED = "unresolved"


@dataclass(frozen=True)
class CancellationReceipt:
    """The selected pending input or the owner and its claimed work at selection."""

    agent_id: str
    thread_id: str
    operation_id: str
    workflow_id: str
    request_id: str | None
    scope: str
    run_id: str | None = None
    generation: StrictInt | None = None
    execution_id: str | None = None
    targeted_requests: tuple[str, ...] = ()
    active: StrictBool = False
    state: CancellationState = CancellationState.REQUESTED
    reason: str | None = None
    acknowledged: StrictBool = False
    cleanup_complete: StrictBool = False
    descendants_complete: StrictBool = False
    unresolved_calls: tuple[str, ...] = ()

    @property
    def terminal(self) -> bool:
        return self.state in (CancellationState.CONFIRMED, CancellationState.ALREADY_FINISHED)


_STOP = TypeAdapter(CancellationReceipt)
CANCELLATION_NOTICE = "stop_notice"
CancellationHandler = Callable[[CancellationReceipt], Awaitable[None]]
RETRY_AFTER = 30.0


def _evidence(data: object) -> CancellationReceipt:
    try:
        stop = _STOP.validate_python(data)
    except ValidationError:
        raise ValueError("invalid cancellation evidence") from None
    if stop.generation is not None and stop.generation < 1:
        raise ValueError("invalid cancellation generation")
    return stop


def _decode(tx: LockedThread, row: Receipt) -> CancellationReceipt:
    stop = _evidence(row.data)
    if (
        (stop.agent_id, stop.thread_id) != (tx.agent_id, tx.thread_id)
        or (stop.operation_id, stop.scope) != (row.key, row.scope)
        or (stop.generation or 0, stop.state) != (row.position, row.state)
    ):
        raise ValueError("inconsistent cancellation receipt")
    return stop


async def _checked(tx: LockedThread, row: Receipt) -> CancellationReceipt:
    """A restored stop row cannot supersede its immutable confirmation notice."""
    stop = _decode(tx, row)
    if stop.state == CancellationState.CONFIRMED:
        notice = await tx.receipts.get(CANCELLATION_NOTICE, stop.operation_id)
        if notice is None or notice.scope != stop.scope or not await _confirms(tx, notice, stop):
            raise ValueError("inconsistent cancellation confirmation")
    return stop


async def lookup(tx: LockedThread, operation_id: str) -> CancellationReceipt | None:
    row = await tx.receipts.get("stop", operation_id)
    return await _checked(tx, row) if row else None


async def save(
    tx: LockedThread, stop: CancellationReceipt, *, schedule: bool = True
) -> CancellationReceipt:
    if (stop.agent_id, stop.thread_id) != (tx.agent_id, tx.thread_id):
        raise ValueError("stop belongs to another thread")
    await tx.receipts.put(
        Receipt(
            "stop",
            stop.operation_id,
            _STOP.dump_python(stop, mode="json"),
            state=stop.state,
            position=stop.generation or 0,
            scope=stop.scope,
            ready_at=time.time() + RETRY_AFTER if schedule and not stop.terminal else None,
        )
    )
    if stop.state == CancellationState.CONFIRMED:
        if stop.run_id and await owns(tx, stop):
            verdict = await tx.receipts.get("verdict", "cancelled")
            # A later withdrawal can become authoritative without starting
            # a new generation. Its proof must survive this late callback.
            if verdict is None or verdict.data.get("owner") != stop.run_id:
                await _verdict(tx, stop.operation_id, stop.run_id)
        if await tx.receipts.get(CANCELLATION_NOTICE, stop.operation_id) is None:
            await tx.receipts.put(
                Receipt(
                    CANCELLATION_NOTICE,
                    stop.operation_id,
                    {"event": _STOP.dump_python(stop, mode="json")},
                    state="pending",
                    position=stop.generation or 0,
                    scope=stop.scope,
                    ready_at=time.time(),
                )
            )
    return stop


async def _confirms(tx: LockedThread, notice: Receipt, stop: CancellationReceipt) -> bool:
    """A notice proves one immutable terminal decision, including its targeted inputs."""
    if not stop.cleanup_complete or not stop.descendants_complete or stop.unresolved_calls:
        return False
    if "event" in notice.data:
        return (
            notice.position == (stop.generation or 0) and _evidence(notice.data["event"]) == stop
        )
    # Older workers stored just the key. Require independent evidence of
    # the same cancelled run or the single withdrawn input.
    if stop.run_id is not None:
        return stop.acknowledged and await _outcome(tx, stop) == "cancelled"
    if len(stop.targeted_requests) != 1 or stop.active:
        return False
    key = stop.targeted_requests[0]
    row = await tx.receipts.get("inbox", key)
    if row is None or row.scope != stop.scope or stop.request_id not in (None, key):
        return False
    message = admission.subject(tx, row)
    return (
        message.workflow_id == stop.workflow_id
        and message.run_id is None
        and message.state == SubmissionState.CANCELLED
        and message.reason == stop.reason
    )


async def notify(
    stores: RuntimeStores,
    target: Due,
    handler: CancellationHandler,
    *,
    scope: str,
    due_by: float,
    lease: float,
) -> bool:
    """An earlier run notification can precede cleanup. Deliver its proof independently."""
    async with stores.thread_transaction(target.agent_id, target.thread_id) as tx:
        notice = await tx.receipts.get(CANCELLATION_NOTICE, target.key)
        if notice is None or notice.scope != scope:
            return False
        row = await tx.receipts.get("stop", target.key)
        stop = _decode(tx, row) if row else None
        if stop is None or stop.state != CancellationState.CONFIRMED or stop.scope != scope:
            raise ValueError("missing confirmation for a cancellation notice")
        if not await _confirms(tx, notice, stop):
            return False
        claim = await claim_delivery(tx, notice, lease_seconds=lease, due_by=due_by)
        if claim is None:
            return False
    return await publish_claim(
        stores, target.agent_id, target.thread_id, claim, lambda: handler(stop)
    )


async def _verdict(tx: LockedThread, operation: str, owner: str | None) -> None:
    await tx.receipts.put(
        Receipt("verdict", "cancelled", {"operation": operation, "owner": owner})
    )


def validate_operation(operation_id: str) -> None:
    if (
        not isinstance(operation_id, str)
        or not operation_id
        or "\0" in operation_id
        or len(operation_id.encode()) > 256
    ):
        raise ValueError("a cancellation operation ID must be 1–256 bytes")


async def routed(
    tx: LockedThread, operation_id: str, *, workflow_id: str, legacy_id: str | None, scope: str
) -> CancellationReceipt | None:
    """Apply the same address check on a retry and after a lost RPC response."""
    validate_operation(operation_id)
    previous = await lookup(tx, operation_id)
    if previous and (
        previous.workflow_id not in (workflow_id, legacy_id) or scope != previous.scope
    ):
        raise ValueError("cancellation operation reused with a different target")
    return previous


async def select(
    tx: LockedThread,
    *,
    operation_id: str,
    request_id: str | None,
    workflow_id: str,
    scope: str,
    legacy_id: str | None = None,
) -> CancellationReceipt:
    """Prefer the active run, then the oldest pending input, then the closed owner."""
    previous = await routed(
        tx, operation_id, workflow_id=workflow_id, legacy_id=legacy_id, scope=scope
    )
    if previous:
        if request_id != previous.request_id:
            raise ValueError("cancellation operation reused with a different target")
        return previous
    stop = CancellationReceipt(
        tx.agent_id, tx.thread_id, operation_id, workflow_id, request_id, scope
    )
    thread = await tx.threads.get(tx.agent_id, tx.thread_id)
    active = thread.active_run_id is not None
    row = None
    if request_id is not None:
        row = await tx.receipts.get("inbox", request_id)
        if row is None:
            raise KeyError(request_id)
    elif not active:
        pending = await tx.receipts.ordered("inbox", state=SubmissionState.ACCEPTED)
        row = pending[0] if pending else None
    if row is not None:
        message = admission.subject(tx, row)
        if row.scope != scope or message.workflow_id != workflow_id:
            raise ValueError("request belongs to another runtime")
        if message.state != SubmissionState.CLAIMED:
            closing = message.state == SubmissionState.ACCEPTED
            if closing:
                message = await admission.cancel_pending(tx, row.key)
                if not active and not await tx.receipts.ordered(
                    "inbox", state=SubmissionState.ACCEPTED
                ):
                    thread.status = ThreadStatus.CANCELLED
                    await tx.threads.update(thread)
                    await _verdict(tx, operation_id, await generations.latest_run_id(tx, thread))
            return await save(
                tx,
                replace(
                    stop,
                    targeted_requests=(row.key,),
                    run_id=message.run_id,
                    generation=message.generation,
                    execution_id=message.execution_id,
                    state=CancellationState.CONFIRMED
                    if closing
                    else CancellationState.ALREADY_FINISHED,
                    reason=message.reason,
                    cleanup_complete=True,
                    descendants_complete=True,
                ),
            )
        if message.run_id != thread.active_run_id or not active:
            raise ValueError("request has no matching active owner")

    run_id, owner = await generations.verified_owner(tx, thread)
    # The old address is only a candidate. Delivery still pins and verifies
    # the actual run before a cancellation can be applied.
    if legacy_id and (owner and owner.workflow_id == legacy_id or active and owner is None):
        stop = replace(stop, workflow_id=legacy_id)
    if owner and (
        owner.scope
        and owner.scope != scope
        or owner.workflow_id
        and owner.workflow_id != stop.workflow_id
    ):
        raise ValueError("owner belongs to another runtime")
    if active and run_id != thread.active_run_id:
        raise ValueError("active owner is inconsistent")
    targets = []
    if active:
        for claim in await tx.receipts.ordered("inbox", state=SubmissionState.CLAIMED):
            member = admission.subject(tx, claim)
            if (
                member.run_id != run_id
                or (claim.scope, member.workflow_id) != (scope, stop.workflow_id)
                or owner is not None
                and (member.generation, member.execution_id) != (owner.number, owner.execution_id)
            ):
                raise ValueError("inconsistent cancellation claim")
            targets.append(claim.key)
    # A slow stop RPC must not allow a late delegation or a child report
    # to start fresh work for this owner. Independent user input stays eligible.
    if run_id:
        await tx.receipts.put(Receipt("closing", run_id, {}))
    return await save(
        tx,
        replace(
            stop,
            run_id=run_id,
            generation=owner.number if owner else None,
            execution_id=owner.execution_id if owner else None,
            targeted_requests=tuple(targets),
            active=active,
        ),
    )


def _describes(owner: generations.Generation | None, stop: CancellationReceipt) -> bool:
    if owner is None:
        return stop.generation is None
    return (
        (owner.run_id, owner.number, owner.execution_id)
        == (stop.run_id, stop.generation, stop.execution_id)
        and (not owner.scope or owner.scope == stop.scope)
        and (not owner.workflow_id or owner.workflow_id == stop.workflow_id)
    )


async def _outcome(tx: LockedThread, stop: CancellationReceipt) -> str | None:
    if not stop.run_id:
        return None
    try:
        owner = await generations.generation(tx, stop.run_id)
    except generations.InvalidGeneration:
        return None
    if not _describes(owner, stop):
        return None
    row = await tx.receipts.get("completion", stop.run_id)
    event = verified_completion(tx, row, owner) if row else None
    return event.outcome if event else None


async def owns(tx: LockedThread, stop: CancellationReceipt) -> bool:
    """Compare the persisted owner even after ordinary close or projection retention."""
    thread = await tx.threads.get(tx.agent_id, tx.thread_id)
    try:
        run_id, owner = await generations.verified_owner(tx, thread)
    except generations.InvalidGeneration:
        return False
    return (
        _describes(owner, stop)
        and run_id == stop.run_id
        and thread.active_run_id in (None, stop.run_id)
    )


@dataclass(frozen=True)
class Delivery:
    """A single attempt to deliver a stable cancellation intent."""

    target: CancellationReceipt
    token: str

    async def check(self, tx: LockedThread) -> tuple[CancellationReceipt, Receipt | None]:
        row = await tx.receipts.get("stop", self.target.operation_id)
        if row is None:
            raise KeyError(self.target.operation_id)
        current = await _checked(tx, row)
        if row.data.get("inflight") != self.token or self.target != current:
            return current, None
        return current, row


async def advance(
    tx: LockedThread,
    delivery: Delivery,
    state: CancellationState,
    *,
    reason: str | None = None,
) -> CancellationReceipt:
    """An RPC that returned late cannot undo a worker acknowledgement."""
    current, lease = await delivery.check(tx)
    if lease is None or current.terminal:
        return current
    if current.acknowledged:
        # This attempt only checked for closure. Failure cannot undo the
        # accepted cancellation, but the missing proof must remain visible.
        if state == CancellationState.UNRESOLVED:
            return await save(tx, replace(current, state=state, reason=reason))
        return current
    return await save(
        tx,
        replace(
            current, state=state, reason=reason, acknowledged=state == CancellationState.ACCEPTED
        ),
    )


async def needs_close_proof(tx: LockedThread, stop: CancellationReceipt) -> bool:
    """After handoff an acknowledged stop may still need one read-only server check."""
    if (
        not stop.acknowledged
        or stop.terminal
        or not stop.descendants_complete
        or stop.cleanup_complete
        or not stop.execution_id
        or not stop.run_id
        or stop.generation is None
    ):
        return False
    try:
        _, head = await generations.verified_owner(
            tx, await tx.threads.get(tx.agent_id, tx.thread_id)
        )
    except generations.InvalidGeneration:
        return False
    return (
        head is not None
        and head.run_id != stop.run_id
        and head.number > stop.generation
        and await tx.receipts.get("closing", stop.run_id) is not None
        and await _outcome(tx, stop) is not None
    )


async def claim(
    tx: LockedThread, operation_id: str, *, scope: str, due_by: float | None = None
) -> tuple[CancellationReceipt, Delivery | None]:
    """Lease a delivery attempt. Another worker can retry after the lease expires."""
    row = await tx.receipts.get("stop", operation_id)
    if row is None or row.scope != scope:
        raise KeyError(operation_id)
    stop = await _checked(tx, row)
    if stop.terminal or (due_by is not None and (row.ready_at is None or row.ready_at > due_by)):
        return stop, None
    if stop.unresolved_calls and stop.cleanup_complete and stop.descendants_complete:
        return stop, None  # only external evidence can settle this obligation
    if (row.data.get("inflight") or stop.state == CancellationState.ACCEPTED) and (
        row.ready_at or 0
    ) > time.time():
        return stop, None
    if not stop.run_id or (not await owns(tx, stop) and not await needs_close_proof(tx, stop)):
        outcome = await _outcome(tx, stop)
        if not stop.acknowledged and outcome is not None and outcome != "cancelled":
            stop = replace(
                stop,
                state=CancellationState.ALREADY_FINISHED,
                reason=outcome,
            )
        else:
            stop = replace(stop, state=CancellationState.UNRESOLVED, reason="no matching owner")
        return await save(tx, stop, schedule=False), None
    delivery = Delivery(stop, uuid4().hex)
    await tx.receipts.put(
        replace(
            row, data={**row.data, "inflight": delivery.token}, ready_at=time.time() + RETRY_AFTER
        )
    )
    return stop, delivery


async def awaiting_cleanup(tx: LockedThread) -> bool:
    return any(stop.active or stop.acknowledged for _, stop in await _pending_stops(tx, None))


async def _pending_stops(
    tx: LockedThread, run_id: str | None
) -> list[tuple[Receipt, CancellationReceipt]]:
    result = []
    for state in (
        CancellationState.REQUESTED,
        CancellationState.UNRESOLVED,
        CancellationState.ACCEPTED,
    ):
        for row in await tx.receipts.ordered("stop", state=state):
            target = _decode(tx, row)
            if run_id is None or target.run_id == run_id:
                result.append((row, target))
    return result


async def _open_calls(
    tx: LockedThread, run_id: str, candidates: list[tuple[Receipt, CancellationReceipt]]
) -> tuple[str, ...]:
    # Older runs might have recorded these obligations only in a stop.
    reported = {call for _, stop in candidates for call in stop.unresolved_calls}
    return await effects.unresolved(tx, run_id, reported=reported)


async def acknowledge(
    tx: LockedThread,
    run_id: str | None,
    *,
    cleanup: bool | None = None,
    descendants: bool | None = None,
) -> None:
    """Join independent acknowledgements only for this generation's cancellation."""
    if run_id is None:
        return
    thread = await tx.threads.get(tx.agent_id, tx.thread_id)
    if thread.active_run_id == run_id or not await tx.receipts.get("closing", run_id):
        return
    candidates = await _pending_stops(tx, run_id)
    if not candidates:
        return
    try:
        _, head = await generations.verified_owner(tx, thread)
    except generations.InvalidGeneration:
        return
    unknown = await _open_calls(tx, run_id, candidates)
    for _, target in candidates:
        outcome = await _outcome(tx, target)
        if head and head.run_id != run_id:
            # An acknowledgement may return after a successor has started.
            # Historical evidence may settle this stop but grants no live authority.
            if target.generation is None or target.generation >= head.number or outcome is None:
                continue
        elif thread.status != ThreadStatus.CANCELLED or not await owns(tx, target):
            continue
        resolved = replace(
            target,
            acknowledged=True,
            cleanup_complete=target.cleanup_complete or cleanup is True,
            descendants_complete=target.descendants_complete or descendants is True,
            unresolved_calls=unknown,
        )
        status = CancellationState.ACCEPTED
        reason = None
        if resolved.cleanup_complete and resolved.descendants_complete:
            if unknown:
                status = CancellationState.UNRESOLVED
                reason = "unresolved tool effects"
            elif outcome is None:
                status = CancellationState.UNRESOLVED
                reason = "missing completion evidence"
            elif outcome == "cancelled":
                status = CancellationState.CONFIRMED
            else:
                status = CancellationState.ALREADY_FINISHED
                reason = outcome
        elif not resolved.descendants_complete and (
            descendants is False or target.reason == "descendant cleanup incomplete"
        ):
            status = CancellationState.UNRESOLVED
            reason = "descendant cleanup incomplete"
        elif not resolved.cleanup_complete and (
            cleanup is False or target.reason == "resource cleanup incomplete"
        ):
            status = CancellationState.UNRESOLVED
            reason = "resource cleanup incomplete"
        await save(
            tx,
            replace(resolved, state=status, reason=reason),
            schedule=not (unknown and resolved.cleanup_complete and resolved.descendants_complete),
        )


async def refresh_verdicts(tx: LockedThread, run_id: str) -> None:
    """An old stop can settle from its own evidence after a successor has started."""
    candidates = await _pending_stops(tx, run_id)
    unknown = await _open_calls(tx, run_id, candidates)
    for row, old in candidates:
        if not old.acknowledged or not old.unresolved_calls:
            continue
        current = replace(old, unresolved_calls=unknown)
        if not (old.cleanup_complete and old.descendants_complete):
            await tx.receipts.put(
                replace(row, data={**row.data, "unresolved_calls": list(unknown)})
            )
        elif unknown:
            await save(tx, current, schedule=False)
        elif (outcome := await _outcome(tx, old)) is None:
            await save(tx, replace(current, reason="missing completion evidence"))
        else:
            cancelled = outcome == "cancelled"
            await save(
                tx,
                replace(
                    current,
                    state=CancellationState.CONFIRMED
                    if cancelled
                    else CancellationState.ALREADY_FINISHED,
                    reason=None if cancelled else outcome,
                ),
            )
