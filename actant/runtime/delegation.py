"""Admit a tool's child request only while its exact parent invocation owns the turn."""

from __future__ import annotations

from typing import Protocol

from actant.infra.blocks import Block
import actant.runtime.admission as admission
import actant.runtime.effects as effects
from actant.runtime.interfaces.receipts import Receipt
from actant.runtime.interfaces.stores import LockedThread, RuntimeStores
from actant.runtime.lineage import LineageConflict, read
from actant.runtime.temporal.generations import current, generation
from actant.runtime.tool_grants import offered
from actant.tools.base import CallContext
from actant.tools.calls import ToolCallRecord


class Admission(Protocol):
    @property
    def stores(self) -> RuntimeStores: ...

    async def admit_message(
        self,
        tx: LockedThread,
        content: str | list[Block],
        *,
        key: str,
        parent: LockedThread,
        parent_thread_id: str,
        parent_run_id: str,
        parent_turn_id: str | None,
        parent_tool_call_id: str | None,
    ) -> admission.MessageReceipt: ...


async def require_invocation(tx: LockedThread, ctx: CallContext) -> ToolCallRecord:
    """Verify the current tool invocation under its thread lock before application writes."""
    if (tx.agent_id, tx.thread_id) != (ctx.agent_id, ctx.thread_id):
        raise LineageConflict("call belongs to a different thread")
    effect = await effects.lookup(tx, ctx.tool_call_id)
    if (
        not effect
        or effect.operation_id != ctx.operation_id
        or effect.token != ctx.invocation_token
        or effect.call_id != ctx.tool_call_id
        or effect.run_id != ctx.run_id
        or effect.state != effects.EffectState.INVOKING
    ):
        raise LineageConflict("the delegating tool no longer owns this operation")
    record = await tx.tool_calls.get(ctx.tool_call_id)
    owner = await current(tx)
    if (
        owner is None
        or owner.run_id != ctx.run_id
        or owner != await generation(tx, ctx.run_id)
        or record.id != ctx.tool_call_id
        or (record.run_id, record.turn_id) != (ctx.run_id, ctx.turn_id)
        or effects.operation_id(record) != ctx.operation_id
        or not await effects.writable(tx, record, effect.expected)
    ):
        raise LineageConflict("the delegating turn has stopped accepting children")
    grant = await offered(tx, record)
    if not grant or grant.arguments != ctx.admitted_arguments:
        raise LineageConflict("the tool invocation no longer matches its admission")
    return record


async def _new_binding(parent: LockedThread, child: LockedThread, ctx: CallContext) -> bool:
    """An explicit follow-up may reopen a verified idle child under a new call."""
    thread = await child.threads.get(child.agent_id, child.thread_id)
    if thread.parent_thread_id != ctx.thread_id:
        raise LineageConflict("a follow-up requires a child of the caller")
    owner = await current(child)
    pending = await child.receipts.ordered("inbox", state=admission.SubmissionState.ACCEPTED)
    if owner is not None and owner != await generation(child, owner.run_id):
        raise LineageConflict("inconsistent child generation")
    if thread.active_run_id is not None or not pending:
        if owner is None or thread.active_run_id not in (None, owner.run_id):
            raise LineageConflict("missing child generation")
        link = await read(child, "lineage", owner.run_id, position=owner.number)
    else:
        link = await read(child, "parent", pending[0].key, position=pending[0].position)
    if (
        link is None
        or not link.matches(thread)
        or (link.agent_id, link.thread_id) != (ctx.agent_id, ctx.thread_id)
        or not link.run_id
        or link.generation is None
    ):
        raise LineageConflict("unverified parent of the previous delegation")
    original = await generation(parent, link.run_id)
    if original is None or (original.run_id, original.number) != (link.run_id, link.generation):
        raise LineageConflict("unverified delegation generation")
    return thread.active_run_id is None and not pending and link.run_id != ctx.run_id


async def admit(
    runtime: Admission,
    ctx: CallContext,
    agent_id: str,
    thread_id: str,
    content: str | list[Block],
    *,
    opening: bool,
    recover: bool = False,
) -> admission.MessageReceipt:
    """One tool invocation can address one child, even after a lost commit reply."""
    if not ctx.operation_id:
        raise LineageConflict("delegation requires an operation ID")
    source = ctx.agent_id, ctx.thread_id
    dest = agent_id, thread_id
    key = f"delegation/{ctx.operation_id}"
    async with runtime.stores.thread_transactions([source, dest]) as group:
        parent, child = group[source], group[dest]
        previous = await parent.receipts.get("delegation", ctx.operation_id)
        identity: dict[str, object] = {
            "agent": agent_id,
            "thread": thread_id,
            "opening": opening,
            "run": ctx.run_id,
            "turn": ctx.turn_id,
            "call": ctx.tool_call_id,
        }
        accepted = await admission.accepted_message(child, key)
        bind_call = opening
        if previous:
            if previous.data != identity or accepted is None:
                raise LineageConflict("delegation already targets another child or request")
            saved = accepted[0]
            link = await read(child, "parent", saved.request_id, position=saved.position)
            if (
                link is None
                or (link.agent_id, link.thread_id, link.run_id) != (*source, ctx.run_id)
                or (
                    opening
                    and (link.turn_id, link.tool_call_id) != (ctx.turn_id, ctx.tool_call_id)
                )
            ):
                raise LineageConflict("unverified child admission")
        else:
            if recover:
                raise LineageConflict("no committed delegation")
            await require_invocation(parent, ctx)
            if accepted is not None:
                raise admission.MessageConflict(accepted[0])
            if opening:
                thread = await child.threads.get(*dest)
                if (
                    thread.parent_thread_id
                    or thread.active_run_id
                    or await current(child) is not None
                    or await child.runs.latest_id(*dest) is not None
                    or await child.receipts.get("sequence", "inbox")
                ):
                    raise LineageConflict("a new delegation requires an unused child")
            else:
                bind_call = await _new_binding(parent, child, ctx)
            await parent.receipts.put(Receipt("delegation", ctx.operation_id, identity))

        return await runtime.admit_message(
            child,
            content,
            key=key,
            parent=parent,
            parent_thread_id=ctx.thread_id,
            parent_run_id=ctx.run_id,
            parent_turn_id=ctx.turn_id if bind_call else None,
            parent_tool_call_id=ctx.tool_call_id if bind_call else None,
        )
