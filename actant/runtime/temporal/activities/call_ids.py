"""Persist a unique call and its matching assistant reference in the turn transaction."""

from dataclasses import replace
import json
from typing import cast

from actant.core import JSONObject, new_id
from actant.llm.messages import Message, ToolCall as LLMToolCall
from actant.runtime.effects import EffectState, lookup
from actant.runtime.interfaces.receipts import Receipt
from actant.runtime.interfaces.stores import LockedThread, ThreadProjections
from actant.runtime.temporal.types import RunTurnInput
from actant.tools.calls import ToolCallRecord, ToolCallStatus


def _parse_tool_args(tool_call: LLMToolCall) -> JSONObject:
    try:
        parsed = json.loads(tool_call.function.arguments or "{}")
    except json.JSONDecodeError:
        return {}
    return cast(JSONObject, parsed) if isinstance(parsed, dict) else {}


def _new_calls(payload: RunTurnInput, assistant: Message) -> list[ToolCallRecord]:
    group_id = new_id("group")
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
            args=_parse_tool_args(tool_call),
        )
        for tool_call in (assistant.tool_calls or [])
    ]


async def stored_calls(
    tx: ThreadProjections, payload: RunTurnInput, assistant: Message
) -> list[ToolCallRecord]:
    if not assistant.tool_calls:
        return []
    by_id = {
        r.id: r
        for r in await tx.tool_calls.get_by_run(payload.run_id)
        if r.turn_id == payload.turn_id
    }
    # Preserve the model's order, even if the store returns the records out of order.
    return [by_id[call.id] for call in assistant.tool_calls]


async def _check_predecessor(tx: LockedThread, call_id: str) -> None:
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
        if alias:
            raise ValueError("missing previous assignment for a provider ID") from None
        return  # Another memory transaction reserved the ID on a separate thread.
    if (prior.agent_id, prior.thread_id) == (tx.agent_id, tx.thread_id) and prior.status in (
        ToolCallStatus.REQUESTED,
        ToolCallStatus.RUNNING,
        ToolCallStatus.WAITING,
    ):
        raise ValueError("cannot reuse a provider ID before its previous call is settled")


async def _allocate(tx: LockedThread, record: ToolCallRecord, offered: set[str]) -> ToolCallRecord:
    if await tx.tool_calls.insert_if_absent(record):
        return record
    await _check_predecessor(tx, record.id)
    for _ in range(3):
        fresh = replace(record, id=new_id("call"))
        if fresh.id not in offered and await tx.tool_calls.insert_if_absent(fresh):
            await tx.receipts.put(
                Receipt("provider_call", record.id, {"id": fresh.id, "turn_id": record.turn_id})
            )
            return fresh
    raise ValueError("could not reserve a unique call ID")


async def allocate_calls(
    tx: LockedThread, payload: RunTurnInput, assistant: Message
) -> tuple[Message, list[ToolCallRecord]]:
    """Reserve IDs in a consistent order, then restore the model's order."""
    if not assistant.tool_calls:
        return assistant, []
    records = _new_calls(payload, assistant)
    offered = {record.id for record in records}
    if len(records) != len(offered) or any(not key.strip() for key in offered):
        raise ValueError("tool call IDs in one response must be unique and nonempty")
    assigned = {
        record.id: await _allocate(tx, record, offered)
        for record in sorted(records, key=lambda r: r.id)
    }
    calls = [replace(call, id=assigned[call.id].id) for call in assistant.tool_calls]
    return replace(assistant, tool_calls=calls), [assigned[record.id] for record in records]
