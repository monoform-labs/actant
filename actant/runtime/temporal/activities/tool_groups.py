"""Publish a complete tool group only under its original thread lock."""

from actant.runtime.interfaces.stores import RuntimeStores
from actant.runtime.temporal.ownership import worker_owns_run
from actant.runtime.temporal.types import ToolGroupInput
from actant.tools.calls import ToolCallStatus

TERMINAL = {ToolCallStatus.COMPLETED, ToolCallStatus.BLOCKED, ToolCallStatus.FAILED}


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
        records = [
            r
            for r in await tx.tool_calls.get_by_run(owner.run_id)
            if (r.agent_id, r.thread_id, r.turn_id, r.group_id)
            == (owner.agent_id, owner.thread_id, owner.turn_id, owner.group_id)
        ]
        if (
            not records
            or sorted(r.id for r in records) != sorted(owner.call_ids)
            or any(r.status not in TERMINAL for r in records)
        ):
            if legacy:
                return
            raise ValueError("tool group is incomplete or has changed ownership")
        for record in sorted(records, key=lambda item: item.id):
            result = record.result if isinstance(record.result, dict) else {"error": "No result"}
            await tx.messages.append_tool_result(
                record.agent_id, record.thread_id, record.turn_id, record.id, record.name, result
            )
