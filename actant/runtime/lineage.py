"""Parent identity belongs to an admission, then to the generation that claimed it."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum, auto

from pydantic import TypeAdapter

from actant.runtime.admission import MessageConflict, MessageReceipt, SubmissionState, prepare
from actant.runtime.interfaces.receipts import Receipt
from actant.runtime.interfaces.stores import LockedThread, RuntimeStores
import actant.runtime.temporal.generations as generations
from actant.runtime.temporal.types import InboundMessage, ThreadInput
from actant.runtime.types.threads import AgentThread, ThreadStatus


@dataclass(frozen=True)
class Parent:
    thread_id: str | None
    agent_id: str | None = None
    run_id: str | None = None
    generation: int | None = None
    turn_id: str | None = None
    tool_call_id: str | None = None

    def matches(self, thread: AgentThread) -> bool:
        return (
            thread.parent_thread_id == self.thread_id
            and thread.parent_turn_id == self.turn_id
            and thread.parent_tool_call_id == self.tool_call_id
        )


_PARENT = TypeAdapter(Parent)


class LineageConflict(ValueError):
    """An admission cannot prove its parent or would change an existing link."""


async def first_owner(tx: LockedThread, owner: generations.Generation) -> int:
    """The first generation in an uninterrupted sequence of automatic replies."""
    chain = await tx.receipts.get("reply_chain", owner.run_id)
    return chain.position if chain else owner.number


class Relation(Enum):
    OWNED = auto()
    INDEPENDENT = auto()
    UNKNOWN = auto()


async def relation(
    parent: LockedThread, run_id: str | None, number: int | None, link: Parent
) -> Relation:
    """A contradictory link neither authorizes work nor proves it is unrelated."""
    if link.thread_id is None:
        return Relation.INDEPENDENT
    if not link.agent_id:
        return Relation.UNKNOWN
    if (parent.agent_id, parent.thread_id) != (link.agent_id, link.thread_id):
        return Relation.INDEPENDENT
    if (run_id, number) == (link.run_id, link.generation):
        return Relation.OWNED
    if (
        not link.run_id
        or not link.generation
        or not run_id
        or not number
        or link.generation >= number
    ):
        return Relation.UNKNOWN
    owner = await generations.current(parent)
    original = await generations.generation(parent, link.run_id)
    if (
        not owner
        or (owner.run_id, owner.number) != (run_id, number)
        or original is None
        or (original.run_id, original.number) != (link.run_id, link.generation)
    ):
        return Relation.UNKNOWN
    if link.generation < await first_owner(parent, owner):
        return Relation.INDEPENDENT
    return Relation.OWNED


async def owns(parent: LockedThread, run_id: str | None, number: int | None, link: Parent) -> bool:
    """Only a verified automatic continuation can inherit an older child."""
    return await relation(parent, run_id, number, link) == Relation.OWNED


async def _same_delegation(
    parent: LockedThread | None, previous: Parent | None, requested: Parent
) -> bool:
    if previous == requested:
        return True
    return bool(
        previous
        and parent
        and (previous.turn_id, previous.tool_call_id)
        == (requested.turn_id, requested.tool_call_id)
        and await owns(parent, requested.run_id, requested.generation, previous)
    )


async def identify(
    stores: RuntimeStores,
    *,
    thread_id: str | None,
    agent_id: str | None,
) -> tuple[str, str] | None:
    """A name with no projection may describe an external, unmanaged parent."""
    if thread_id is None:
        if agent_id is not None:
            raise LineageConflict("parent agent requires a parent thread")
        return None
    if agent_id is not None:
        await stores.threads.get(agent_id, thread_id)
        return agent_id, thread_id
    matches = await stores.threads.list_named(thread_id)
    if len(matches) > 1:
        raise LineageConflict("ambiguous parent thread, supply parent_agent_id")
    return (matches[0].agent_id, thread_id) if matches else None


async def read(
    tx: LockedThread, kind: str, key: str, *, position: int | None = None
) -> Parent | None:
    row = await tx.receipts.get(kind, key)
    if row and position is not None and row.position != position:
        return None
    return _PARENT.validate_python(row.data) if row else None


async def _resolve(
    tx: LockedThread, parent: LockedThread | None, thread_id: str | None, run_id: str | None
) -> Parent:
    if parent is None:
        if run_id is not None:
            raise LineageConflict("missing parent for selected run")
        return Parent(thread_id)
    if parent.group is not tx.group or parent.thread_id != thread_id:
        raise LineageConflict("parent must be locked with its child")
    if (parent.agent_id, thread_id) == (tx.agent_id, tx.thread_id):
        raise LineageConflict("a thread cannot be its own parent")
    thread = await parent.threads.get(parent.agent_id, parent.thread_id)
    owner = await generations.current(parent)
    current = await generations.latest_run_id(parent, thread)
    if current is None and await parent.receipts.get("sequence", "inbox"):
        raise LineageConflict("a queued parent has no owning run yet")
    if run_id is not None and current != run_id:
        raise LineageConflict("the parent run changed")
    if thread.active_run_id not in (None, current):
        raise LineageConflict("the parent owner is inconsistent")
    if thread.status == ThreadStatus.CANCELLED or (
        current and await parent.receipts.get("closing", current)
    ):
        raise LineageConflict("the parent has stopped accepting children")
    return Parent(thread_id, parent.agent_id, current, owner.number if owner else None)


async def admit(
    tx: LockedThread,
    settings: ThreadInput,
    message: InboundMessage,
    *,
    scope: str,
    workflow_id: str,
    parent: LockedThread | None = None,
    run_id: str | None = None,
    turn_id: str | None = None,
    tool_call_id: str | None = None,
) -> tuple[MessageReceipt, bool]:
    pending = await prepare(tx, settings, message, scope=scope, workflow_id=workflow_id)
    await _attach(
        tx,
        pending.receipt,
        created=bool(pending.rows),
        thread_id=settings.parent_thread_id,
        parent=parent,
        run_id=run_id,
        turn_id=turn_id,
        tool_call_id=tool_call_id,
    )
    return await pending.publish()


async def _attach(
    tx: LockedThread,
    receipt: MessageReceipt,
    *,
    created: bool,
    thread_id: str | None,
    parent: LockedThread | None,
    run_id: str | None,
    turn_id: str | None,
    tool_call_id: str | None,
) -> None:
    """Attach the opening while both writers are locked. Never rebind a retry."""
    if not created:
        saved = await read(tx, "parent", receipt.request_id)
        if saved and (
            (parent is not None and saved.agent_id != parent.agent_id)
            or (run_id is not None and run_id != saved.run_id)
            or (turn_id is not None and turn_id != saved.turn_id)
            or (tool_call_id is not None and tool_call_id != saved.tool_call_id)
        ):
            raise MessageConflict(receipt)
        return

    related = await _resolve(tx, parent, thread_id, run_id)
    thread = await tx.threads.get(tx.agent_id, tx.thread_id)
    if tool_call_id is not None:
        if parent is None:
            raise LineageConflict("a parent call requires its owning thread")
        call = await parent.tool_calls.get(tool_call_id)
        if (call.agent_id, call.thread_id, call.run_id) != (
            related.agent_id,
            related.thread_id,
            related.run_id,
        ) or (turn_id is not None and turn_id != call.turn_id):
            raise LineageConflict("call belongs to another parent turn")
        turn_id = call.turn_id
    if thread_id is not None:
        if thread.parent_thread_id not in (None, thread_id):
            raise LineageConflict("a different parent already owns this thread")
        if turn_id is None and tool_call_id is None:
            turn_id, tool_call_id = thread.parent_turn_id, thread.parent_tool_call_id
        related = Parent(
            thread_id, related.agent_id, related.run_id, related.generation, turn_id, tool_call_id
        )
        if thread.active_run_id is not None:
            active = await read(tx, "lineage", thread.active_run_id)
            if not await _same_delegation(parent, active, related):
                raise LineageConflict("a different parent owns the active run")

    pending = await tx.receipts.ordered("inbox", state=SubmissionState.ACCEPTED)
    for row in pending:
        if row.key != receipt.request_id:
            other = await read(tx, "parent", row.key)
            if other is not None and not await _same_delegation(parent, other, related):
                raise LineageConflict("queued work belongs to a different parent")
    link = Receipt(
        "parent",
        receipt.request_id,
        _PARENT.dump_python(related, mode="json"),
        position=receipt.position,
    )
    if thread_id is not None and not related.matches(thread):
        thread.parent_thread_id = thread_id
        thread.parent_turn_id = turn_id
        thread.parent_tool_call_id = tool_call_id
        await tx.threads.update(thread)
    await tx.receipts.put(link)


async def assign(
    tx: LockedThread, owner: generations.Generation, opening: list[InboundMessage]
) -> None:
    """Bind the child generation to its exact opening, even across a workflow restart."""
    for message in opening:
        if message.request_id is not None:
            link = await read(tx, "parent", message.request_id)
            if link is not None:
                await tx.receipts.put(
                    Receipt(
                        "lineage",
                        owner.run_id,
                        _PARENT.dump_python(link, mode="json"),
                        position=owner.number,
                    )
                )
                return
