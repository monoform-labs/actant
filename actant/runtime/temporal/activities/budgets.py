"""The run's charge is independent of the thread-wide transcript position."""

from temporalio.exceptions import ApplicationError

from actant.runtime.interfaces.receipts import Receipt
from actant.runtime.interfaces.stores import LockedThread
from actant.runtime.temporal.generations import generation
from actant.runtime.temporal.types import RunTurnInput
from actant.runtime.types.threads import AgentRun, AgentThread


def next_ordinal(payload: RunTurnInput, run: AgentRun) -> int:
    """Gaps require an explicit workflow ordinal and independent thread evidence."""
    position = payload.run_turn_index
    if position is None:
        position = run.turn_count + 1
    if type(position) is not int or position <= run.turn_count or position > run.max_turns:
        raise ValueError("turn ordinal outside the remaining run budget")
    return position


async def _validate(
    tx: LockedThread, payload: RunTurnInput, thread: AgentThread, run: AgentRun, position: int
) -> None:
    if (
        type(run.turn_count) is not int
        or type(run.max_turns) is not int
        or type(thread.turn_count) is not int
        or type(payload.turn_index) is not int
        or type(position) is not int
        or not 0 <= run.turn_count <= thread.turn_count
        or not max(1, run.turn_count) <= position <= min(run.max_turns, payload.turn_index)
    ):
        raise ValueError("invalid turn counter")
    owner = await generation(tx, run.id)
    if owner and (
        owner.started.max_turns != run.max_turns
        or position > payload.turn_index - owner.started.turn_count
    ):
        raise ValueError("turn budget contradicts the original start")


async def validate_next(
    tx: LockedThread, payload: RunTurnInput, thread: AgentThread, run: AgentRun
) -> None:
    """Check a fresh request before host work and again under the commit lock."""
    position = next_ordinal(payload, run)
    await _validate(tx, payload, thread, run, position)
    previous = await tx.receipts.get("budget", run.id)
    if previous and (previous.position != run.turn_count or position != previous.position + 1):
        raise ValueError("turn ordinal contradicts the last recorded charge")


def _recover(
    payload: RunTurnInput, thread: AgentThread, run: AgentRun, last: Receipt | None
) -> int:
    """An older worker may have written the thread counter, then the run counter."""
    position = payload.run_turn_index
    if position is None:
        if last and last.data["turn_id"] == payload.turn_id:
            position = last.position
        elif run.turn_count == 0:
            position = 1
        elif run.turn_count == thread.turn_count:
            position = run.turn_count
        else:
            raise ApplicationError(
                "ambiguous legacy turn budget, supply the workflow's run_turn_index",
                type="UnresolvedTurnBudget",
                non_retryable=True,
            )
    if last:
        same = last.data["turn_id"] == payload.turn_id
        if position != last.position + int(not same) or run.turn_count < last.position:
            raise ValueError("recovered charge contradicts the last recorded charge")
    return position


async def record(
    tx: LockedThread, payload: RunTurnInput, thread: AgentThread, run: AgentRun
) -> None:
    """Repair a legacy partial write only with evidence from this run."""
    if thread.turn_count < payload.turn_index:
        await validate_next(tx, payload, thread, run)
        position = next_ordinal(payload, run)
        thread.turn_count = payload.turn_index
        await tx.threads.update(thread)
    else:
        position = _recover(payload, thread, run, await tx.receipts.get("budget", run.id))
        await _validate(tx, payload, thread, run, position)
    if position > run.turn_count:
        run.turn_count = position
        await tx.runs.update(run)
    await tx.receipts.put(
        Receipt("budget", run.id, {"turn_id": payload.turn_id}, position=position)
    )
