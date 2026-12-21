"""What a consumer can project from one serialized observation of the thread."""

from dataclasses import dataclass

from actant.runtime.admission import SubmissionState
from actant.runtime.completion import RunCompletion
from actant.runtime.interfaces.receipts import Receipt
from actant.runtime.interfaces.stores import LockedThread
from actant.runtime.notifications import verified_completion
from actant.runtime.stops import CancellationReceipt, lookup
from actant.runtime.temporal import generations
from actant.runtime.types.threads import ThreadStatus


@dataclass(frozen=True)
class ThreadSnapshot:
    status: ThreadStatus
    run_id: str | None
    active: bool
    queued: bool
    completion: RunCompletion | None
    cancellation: CancellationReceipt | None

    @property
    def busy(self) -> bool:
        return self.active or self.queued


async def _completion(tx: LockedThread, run_id: str | None) -> RunCompletion | None:
    if not run_id:
        return None
    row = await tx.receipts.get("completion", run_id)
    if row is None:
        return None
    owner = await generations.current(tx)
    if owner != await generations.generation(tx, run_id):
        return None
    return verified_completion(tx, row, owner)


async def thread_snapshot(tx: LockedThread) -> ThreadSnapshot:
    """Include a queued successor even before its workflow starts.

    A cancelled thread alone is not evidence that cleanup has finished.
    A confirmed withdrawal may supersede a prior run without creating a new one.
    """
    thread = await tx.threads.get(tx.agent_id, tx.thread_id)
    current = await generations.latest_run_id(tx, thread)
    pending = await tx.receipts.ordered("inbox", state=SubmissionState.ACCEPTED)
    stop = None
    if thread.status == ThreadStatus.CANCELLED:
        proof = await tx.receipts.get("verdict", "cancelled")
        if proof and proof.data["owner"] == current:
            stop = await lookup(tx, str(proof.data["operation"]))
    return ThreadSnapshot(
        thread.status,
        current,
        thread.active_run_id is not None,
        bool(pending),
        await _completion(tx, current),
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
    current = await tx.receipts.get("sequence", "observation")
    if current is not None and current.data == identity:
        return current.position, snapshot
    revision = current.position + 1 if current else 1
    await tx.receipts.put(Receipt("sequence", "observation", identity, position=revision))
    return revision, snapshot
