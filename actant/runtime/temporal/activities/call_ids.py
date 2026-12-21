"""Persist a unique call and its matching assistant reference in the turn transaction."""

from dataclasses import replace
from typing import Protocol, runtime_checkable

from actant.core import new_id
from actant.llm.arguments import parse_arguments
from actant.llm.messages import Message
from actant.runtime.effects import EffectState, lookup
from actant.runtime.interfaces.receipts import Receipt
from actant.runtime.session import referenced_call_ids
from actant.runtime.interfaces.stores import LockedThread, ThreadProjections
from actant.runtime.temporal.activities.decisions import fingerprint
from actant.runtime.temporal.types import RunTurnInput
from actant.tools.calls import ToolCallRecord, ToolCallStatus


def _identity(value: str) -> bool:
    if not isinstance(value, str) or not value.strip() or "\0" in value:
        return False
    try:
        value.encode("utf-8")
    except UnicodeError:
        return False
    return True


def _requested(payload: RunTurnInput, assistant: Message, group_id: str) -> list[ToolCallRecord]:
    calls = assistant.tool_calls or []
    if any(not _identity(call.id) for call in calls) or len({c.id for c in calls}) != len(calls):
        raise ValueError("tool call IDs in one response must be unique and nonempty")
    for call in calls:
        if call.type != "function" or not _identity(call.function.name):
            raise ValueError("expected a named tool function")
    return [
        ToolCallRecord(
            id=tool_call.id,
            group_id=group_id,
            run_id=payload.run_id,
            agent_id=payload.agent_id,
            thread_id=payload.thread_id,
            turn_id=payload.turn_id,
            turn_index=payload.turn_index,
            name=tool_call.function.name,
            args=parse_arguments(tool_call.function.arguments),
        )
        for tool_call in calls
    ]


async def stored_calls(
    tx: ThreadProjections, payload: RunTurnInput, assistant: Message
) -> list[ToolCallRecord]:
    records = [
        r for r in await tx.tool_calls.get_by_run(payload.run_id) if r.turn_id == payload.turn_id
    ]
    if not records and not assistant.tool_calls:
        return []
    if not records or not _identity(records[0].group_id):
        raise ValueError("missing recovered tool call group")
    expected = _requested(payload, assistant, records[0].group_id)
    by_id = {r.id: r for r in records}
    if len(by_id) != len(records) or len(records) != len(expected):
        raise ValueError("inconsistent recovered tool call set")
    ordered = []
    for request in expected:
        record = by_id.get(request.id)
        if record is None or (
            record.agent_id,
            record.thread_id,
            record.run_id,
            record.group_id,
            record.turn_index,
            record.name,
            fingerprint(record.args),
        ) != (
            payload.agent_id,
            payload.thread_id,
            payload.run_id,
            request.group_id,
            payload.turn_index,
            request.name,
            fingerprint(request.args),
        ):
            raise ValueError("recovered tool call differs from the assistant request")
        ordered.append(record)
    return ordered


@runtime_checkable
class _CallIndex(Protocol):
    async def referenced_calls(
        self, agent_id: str, thread_id: str, candidates: set[str]
    ) -> set[str]: ...


async def _referenced(tx: LockedThread, candidates: set[str]) -> set[str]:
    """Include assistant requests even when their old row or reply was pruned."""
    if isinstance(tx.messages, _CallIndex):
        return await tx.messages.referenced_calls(tx.agent_id, tx.thread_id, candidates)
    rows = await tx.messages.list_for_thread(tx.agent_id, tx.thread_id)
    return referenced_call_ids(rows, candidates)


async def _check_predecessor(tx: LockedThread, call_id: str) -> bool:
    # Some providers restart their sequence each turn. Follow the most recent
    # assignment on this thread even if the original belongs to another thread.
    alias = await tx.receipts.get("provider_call", call_id)
    previous = str(alias.data["id"]) if alias else call_id
    effect = await lookup(tx, previous)
    if effect and effect.state in (
        EffectState.PREPARING,
        EffectState.INVOKING,
        EffectState.UNRESOLVED,
    ):
        raise ValueError("cannot reuse a provider ID with an unresolved effect")
    try:
        prior = await tx.tool_calls.get(previous)
    except KeyError:
        if alias or effect or await tx.receipts.get("tool_admission", previous):
            raise ValueError("missing previous assignment for a provider ID") from None
        return False
    if alias and (prior.agent_id, prior.thread_id, prior.turn_id) != (
        tx.agent_id,
        tx.thread_id,
        alias.data.get("turn_id"),
    ):
        raise ValueError("provider ID belongs to another assignment")
    if (prior.agent_id, prior.thread_id) == (tx.agent_id, tx.thread_id) and prior.status in (
        ToolCallStatus.REQUESTED,
        ToolCallStatus.RUNNING,
        ToolCallStatus.WAITING,
    ):
        raise ValueError("cannot reuse a provider ID before its previous call is settled")
    return True


async def _allocate(
    tx: LockedThread, record: ToolCallRecord, offered: set[str], used: set[str]
) -> ToolCallRecord:
    known = await _check_predecessor(tx, record.id)
    if not known and record.id not in used and await tx.tool_calls.insert_if_absent(record):
        return record
    for _ in range(3):
        fresh = replace(record, id=new_id("call"))
        if (
            fresh.id in offered
            or await _referenced(tx, {fresh.id})
            or await tx.receipts.get("provider_call", fresh.id)
            or await tx.receipts.get("tool_admission", fresh.id)
            or await tx.receipts.get("effect", fresh.id)
        ):
            continue
        if await tx.tool_calls.insert_if_absent(fresh):
            return fresh
    raise ValueError("could not reserve a unique call ID")


async def allocate_calls(
    tx: LockedThread, payload: RunTurnInput, assistant: Message
) -> tuple[Message, list[ToolCallRecord]]:
    """Reserve IDs in a consistent order, then restore the model's order."""
    if not assistant.tool_calls:
        return assistant, []
    records = _requested(payload, assistant, new_id("group"))
    offered = {record.id for record in records}
    used = await _referenced(tx, offered)
    assigned = {}
    for record in sorted(records, key=lambda r: r.id):
        reserved = await _allocate(tx, record, offered, used)
        await tx.receipts.put(
            Receipt("provider_call", record.id, {"id": reserved.id, "turn_id": record.turn_id})
        )
        assigned[record.id] = reserved
    calls = [replace(call, id=assigned[call.id].id) for call in assistant.tool_calls]
    return replace(assistant, tool_calls=calls), [assigned[record.id] for record in records]
