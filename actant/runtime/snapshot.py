"""What a consumer can project from one serialized observation of the thread."""

from dataclasses import dataclass

from actant.runtime.admission import SubmissionState
from actant.runtime.completion import RunCompletion
from actant.runtime.interfaces.receipts import Receipt
from actant.runtime.interfaces.stores import LockedThread
from actant.runtime.notifications import verified_completion
from actant.runtime.stops import CancellationReceipt, lookup
from actant.runtime.temporal import generations
from actant.runtime.types.threads import AgentThread, ThreadStatus


@dataclass(frozen=True)
class ThreadSnapshot:
    status: ThreadStatus
    run_id: str | None
    active: bool
    queued: bool
    completion: RunCompletion | None
    cancellation: CancellationReceipt | None
    owner_verified: bool = True

    @property
    def busy(self) -> bool:
        # A consumer must not treat an uncertain owner as a safe idle slot.
        return not self.owner_verified or self.active or self.queued


async def thread_snapshot(tx: LockedThread) -> ThreadSnapshot:
    """Include a queued successor even before its workflow starts.

    A cancelled thread alone is not evidence that cleanup has finished.
    A confirmed withdrawal may supersede a prior run without creating a new one.
    """
    thread = await tx.threads.get(tx.agent_id, tx.thread_id)
    pending = await tx.receipts.ordered("inbox", state=SubmissionState.ACCEPTED)
    try:
        current, owner = await generations.verified_owner(tx, thread)
    except generations.InvalidGeneration:
        return uncertain(thread, bool(pending))
    completion = await tx.receipts.get("completion", current) if current else None
    return await snapshot_of(tx, thread, bool(pending), current, owner, completion)


def uncertain(thread: AgentThread, queued: bool) -> ThreadSnapshot:
    return ThreadSnapshot(
        thread.status,
        None,
        thread.active_run_id is not None,
        queued,
        None,
        None,
        owner_verified=False,
    )


async def snapshot_of(
    tx: LockedThread,
    thread: AgentThread,
    queued: bool,
    current: str | None,
    owner: generations.Generation | None,
    completion: Receipt | None,
) -> ThreadSnapshot:
    stop = None
    if thread.status == ThreadStatus.CANCELLED:
        proof = await tx.receipts.get("verdict", "cancelled")
        if proof and proof.data["owner"] == current:
            stop = await lookup(tx, str(proof.data["operation"]))
    return ThreadSnapshot(
        thread.status,
        current,
        thread.active_run_id is not None,
        queued,
        verified_completion(tx, completion, owner) if completion else None,
        stop,
    )


async def observe(tx: LockedThread) -> tuple[int, ThreadSnapshot]:
    """Order distinct observations for asynchronous status mirrors.

    This is a delivery cursor. A consumer may miss intermediate states.
    Use the owning transaction for admission decisions.
    """
    snapshot = await thread_snapshot(tx)
    inbox = await tx.receipts.get("sequence", "inbox")
    identity: dict[str, object] = {
        "status": snapshot.status.value,
        "run": snapshot.run_id,
        "active": snapshot.active,
        "queued": snapshot.queued,
        "position": inbox.position if inbox else 0,
        "terminal": snapshot.completion is not None,
        "confirmation": snapshot.cancellation.operation_id if snapshot.cancellation else None,
    }
    if not snapshot.owner_verified:
        identity["owner_verified"] = False
    current = await tx.receipts.get("sequence", "observation")
    if current is not None and current.data == identity:
        return current.position, snapshot
    revision = current.position + 1 if current else 1
    await tx.receipts.put(Receipt("sequence", "observation", identity, position=revision))
    return revision, snapshot
