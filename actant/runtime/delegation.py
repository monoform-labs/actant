"""Admit a tool's child request only while its exact parent invocation owns the turn."""

from __future__ import annotations

from typing import Protocol

from actant.infra.blocks import Block
import actant.runtime.admission as admission
import actant.runtime.effects as effects
from actant.runtime.interfaces.receipts import Receipt
from actant.runtime.interfaces.stores import LockedThread, RuntimeStores
from actant.runtime.lineage import LineageConflict, read
from actant.runtime.stops import CancellationReceipt
import actant.runtime.drains as drains
from actant.runtime.temporal.generations import InvalidGeneration, current, generation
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


class Stopper(Protocol):
    async def stage_thread_stop(
        self, tx: LockedThread, *, operation_id: str
    ) -> tuple[CancellationReceipt, ...]: ...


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


async def _verify_child(parent: LockedThread, child: LockedThread, ctx: CallContext) -> bool:
    """Prove the child's ownership. Only an idle child can be bound to a new call."""
    thread = await child.threads.get(child.agent_id, child.thread_id)
    if thread.parent_thread_id != ctx.thread_id:
        raise LineageConflict("a follow-up requires a child of the caller")
    try:
        owner = await current(child)
        if owner is not None and owner != await generation(child, owner.run_id):
            raise LineageConflict("inconsistent child generation")
    except InvalidGeneration as exc:
        raise LineageConflict("inconsistent child generation") from exc
    pending = await child.receipts.ordered("inbox", state=admission.SubmissionState.ACCEPTED)

    # A stop can select several queued messages. Each must prove the parent,
    # even when there is also an active generation.
    async def verify(kind: str, key: str, position: int) -> str:
        link = await read(child, kind, key, position=position)
        if (
            link is None
            or not link.matches(thread)
            or (link.agent_id, link.thread_id) != (ctx.agent_id, ctx.thread_id)
            or not link.run_id
            or link.generation is None
        ):
            raise LineageConflict("unverified parent of the previous delegation")
        original = await generation(parent, link.run_id)
        if original is None or (original.run_id, original.number) != (
            link.run_id,
            link.generation,
        ):
            raise LineageConflict("unverified delegation generation")
        return link.run_id

    idle = thread.active_run_id is None and not pending
    rebind = False
    if thread.active_run_id is not None or idle:
        if owner is None or thread.active_run_id not in (None, owner.run_id):
            raise LineageConflict("missing child generation")
        prior = await verify("lineage", owner.run_id, owner.number)
        rebind = idle and prior != ctx.run_id
    for row in pending:
        await verify("parent", row.key, row.position)
    return rebind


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
                bind_call = await _verify_child(parent, child, ctx)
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


async def stage_stop(
    runtime: Stopper,
    parent: LockedThread,
    child: LockedThread,
    ctx: CallContext,
    *,
    scope: str,
    workflows: tuple[str, str],
) -> str:
    """Bind one parent invocation to one durable selection before dispatch."""
    if (
        not ctx.operation_id
        or parent.group is not child.group
        or (parent.agent_id, parent.thread_id) != (ctx.agent_id, ctx.thread_id)
        or (child.agent_id, child.thread_id) == (ctx.agent_id, ctx.thread_id)
    ):
        raise LineageConflict("child stop requires a different, jointly locked child")
    key = f"child-stop/{ctx.operation_id}"
    identity: dict[str, object] = {
        "action": "stop",
        "agent": child.agent_id,
        "thread": child.thread_id,
        "run": ctx.run_id,
        "turn": ctx.turn_id,
        "call": ctx.tool_call_id,
    }
    previous = await parent.receipts.get("delegation", ctx.operation_id)
    batch = await drains.read(child, key)
    if previous:
        if previous.data != identity or previous.scope != scope or batch is None:
            raise LineageConflict("unverified prior child stop")
    else:
        if batch is not None:
            raise LineageConflict("child stop is missing its parent")
        await require_invocation(parent, ctx)
        owner = await current(parent)
        if (
            owner is None
            or (owner.scope and owner.scope != scope)
            or (owner.workflow_id and owner.workflow_id not in workflows)
        ):
            raise LineageConflict("the calling parent belongs to a different runtime")
        await _verify_child(parent, child, ctx)
        await parent.receipts.put(Receipt("delegation", ctx.operation_id, identity, scope=scope))
    await runtime.stage_thread_stop(child, operation_id=key)
    return key
