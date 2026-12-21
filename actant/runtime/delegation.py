"""Admit a tool's child request only while its exact parent invocation owns the turn."""

from __future__ import annotations

from typing import Protocol

from actant.infra.blocks import Block
import actant.runtime.admission as admission
import actant.runtime.effects as effects
from actant.runtime.interfaces.receipts import Receipt
from actant.runtime.interfaces.stores import LockedThread, RuntimeStores
from actant.runtime.lineage import LineageConflict, read
from actant.runtime.temporal.generations import current
from actant.tools.base import CallContext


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


async def _authorize(tx: LockedThread, ctx: CallContext) -> None:
    effect = await effects.lookup(tx, ctx.tool_call_id)
    if (
        not effect
        or effect.operation_id != ctx.operation_id
        or effect.run_id != ctx.run_id
        or effect.state != effects.EffectState.INVOKING
    ):
        raise LineageConflict("the delegating tool no longer owns this operation")
    record = await tx.tool_calls.get(ctx.tool_call_id)
    if (record.run_id, record.turn_id) != (ctx.run_id, ctx.turn_id) or not await effects.writable(
        tx, record, effect.expected
    ):
        raise LineageConflict("the delegating turn is no longer active")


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
        if previous:
            if previous.data != identity or accepted is None:
                raise LineageConflict("delegation already targets another child or request")
        else:
            if recover:
                raise LineageConflict("no committed delegation")
            await _authorize(parent, ctx)
            if accepted is not None:
                raise admission.MessageConflict(accepted[0])
            thread = await child.threads.get(*dest)
            owner = await current(child)
            if opening:
                if (
                    thread.parent_thread_id
                    or thread.active_run_id
                    or owner is not None
                    or await child.runs.latest_id(*dest) is not None
                    or await child.receipts.get("sequence", "inbox")
                ):
                    raise LineageConflict("a new delegation requires an unused child")
            else:
                if thread.parent_thread_id != ctx.thread_id:
                    raise LineageConflict("a follow-up requires a child of the caller")
                if owner:
                    link = await read(child, "lineage", owner.run_id)
                    if not link or (link.agent_id, link.thread_id) != source:
                        raise LineageConflict("unverified parent of the previous delegation")
                elif not await child.receipts.ordered("inbox", state="accepted"):
                    raise LineageConflict("unknown delegation")
            await parent.receipts.put(Receipt("delegation", ctx.operation_id, identity))

        return await runtime.admit_message(
            child,
            content,
            key=key,
            parent=parent,
            parent_thread_id=ctx.thread_id,
            parent_run_id=ctx.run_id,
            parent_turn_id=ctx.turn_id if opening else None,
            parent_tool_call_id=ctx.tool_call_id if opening else None,
        )
