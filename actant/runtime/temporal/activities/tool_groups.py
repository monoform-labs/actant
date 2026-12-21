"""Publish a complete tool group only under its original thread lock."""

from collections.abc import Sequence
from typing import Protocol, runtime_checkable

from actant.runtime.interfaces.stores import LockedThread, RuntimeStores
from actant.runtime.effects import open_attempts
from actant.runtime.temporal.ownership import worker_owns_run
from actant.runtime.temporal.types import ToolGroupInput, TurnResult
from actant.tools.calls import ToolCallRecord, ToolCallStatus

TERMINAL = {ToolCallStatus.COMPLETED, ToolCallStatus.BLOCKED, ToolCallStatus.FAILED}


@runtime_checkable
class _GroupReader(Protocol):
    async def get_for_publication(
        self, agent_id: str, thread_id: str, run_id: str, turn_id: str, group_id: str
    ) -> list[ToolCallRecord]: ...


@runtime_checkable
class _GroupWriter(Protocol):
    async def append_tool_results(
        self,
        agent_id: str,
        thread_id: str,
        turn_id: str,
        results: Sequence[tuple[str, str, object]],
    ) -> None: ...


async def _members(tx: LockedThread, owner: ToolGroupInput) -> list[ToolCallRecord]:
    if isinstance(tx.tool_calls, _GroupReader):
        rows = await tx.tool_calls.get_for_publication(
            tx.agent_id, tx.thread_id, owner.run_id, owner.turn_id, owner.group_id
        )
    else:
        rows = await tx.tool_calls.get_by_run(owner.run_id)
    return [
        r
        for r in rows
        if (r.agent_id, r.thread_id, r.run_id, r.turn_id, r.group_id)
        == (tx.agent_id, tx.thread_id, owner.run_id, owner.turn_id, owner.group_id)
    ]


async def settled(tx: LockedThread, run_id: str, turn: TurnResult) -> bool:
    """A completed activity alone cannot prove all siblings returned and were paired."""
    if not turn.tool_calls:
        return True
    expected = {call.id: call for call in turn.tool_calls}
    if len(expected) != len(turn.tool_calls):
        return False
    records = [r for r in await tx.tool_calls.get_by_run(run_id) if r.turn_id == turn.turn_id]
    if len(records) != len(expected):
        return False
    for record in records:
        call = expected.get(record.id)
        if (
            not call
            or record.status not in TERMINAL
            or (record.agent_id, record.thread_id) != (tx.agent_id, tx.thread_id)
            or record.run_id != run_id
            or record.run_id != call.run_id
            or (record.group_id, record.name) != (call.group_id, call.name)
            or (record.turn_id, record.turn_index) != (call.turn_id, call.turn_index)
            or record.turn_index != turn.turn_index
        ):
            return False
    messages = await tx.messages.list_for_turn(tx.agent_id, tx.thread_id, turn.turn_id)
    pairs = [(m.tool_call_id, m.name) for m in messages if m.role == "tool"]
    return len(pairs) == len(expected) and set(pairs) == {(c.id, c.name) for c in turn.tool_calls}


async def publish(stores: RuntimeStores, group: ToolGroupInput | str) -> bool | None:
    """True when the caller must cancel. Older histories returned None."""
    if isinstance(group, ToolGroupInput):
        return await _publish(stores, group, legacy=False)
    # A pre-upgrade short ID can span several threads. Use the index only
    # to discover candidates. Authorize each group independently under lock.
    candidates: dict[tuple[str, str, str, str], list[str]] = {}
    for call in await stores.tool_calls.get_group(group):
        key = call.agent_id, call.thread_id, call.run_id, call.turn_id
        candidates.setdefault(key, []).append(call.id)
    for owner, ids in candidates.items():
        await _publish(stores, ToolGroupInput(*owner, group, ids), legacy=True)


async def _publish(stores: RuntimeStores, owner: ToolGroupInput, *, legacy: bool) -> bool | None:
    async with stores.thread_transaction(owner.agent_id, owner.thread_id) as tx:
        if not await worker_owns_run(tx, owner.run_id):
            return
        if not legacy and await tx.receipts.get("closing", owner.run_id):
            # The cancellation activity pairs even the unfinished group members.
            return True
        records = await _members(tx, owner)
        expected = set(owner.call_ids)
        if (
            not records
            or len(expected) != len(owner.call_ids)
            or len(expected) != len(records)
            or {r.id for r in records} != expected
            or any(r.status not in TERMINAL for r in records)
            or any(effect.call_id in expected for effect in await open_attempts(tx, owner.run_id))
        ):
            if legacy:
                return
            raise ValueError("tool group is incomplete or has changed ownership")
        results = [
            (r.id, r.name, r.result if isinstance(r.result, dict) else {"error": "No result"})
            for r in sorted(records, key=lambda item: item.id)
        ]
        if isinstance(tx.messages, _GroupWriter):
            await tx.messages.append_tool_results(
                tx.agent_id, tx.thread_id, owner.turn_id, results
            )
        else:
            for key, name, result in results:
                await tx.messages.append_tool_result(
                    tx.agent_id, tx.thread_id, owner.turn_id, key, name, result
                )
            saved = await tx.messages.list_for_turn(tx.agent_id, tx.thread_id, owner.turn_id)
            pairs = [
                (m.tool_call_id, m.name)
                for m in saved
                if m.role == "tool" and m.tool_call_id in expected
            ]
            if len(pairs) != len(expected) or set(pairs) != {(r.id, r.name) for r in records}:
                raise ValueError("tool result already paired with a different request")
