"""Parent identity belongs to an admission, then to the generation that claimed it."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum, auto
from typing import Protocol, runtime_checkable

from pydantic import StrictInt, TypeAdapter, ValidationError

from actant.runtime.admission import MessageConflict, MessageReceipt, SubmissionState, prepare
from actant.runtime.interfaces.receipts import Receipt, read_many
from actant.runtime.interfaces.stores import LockedThread, RuntimeStores
import actant.runtime.temporal.generations as generations
from actant.runtime.temporal.types import InboundMessage, ThreadInput
from actant.runtime.types.threads import AgentThread, ThreadStatus


@dataclass(frozen=True)
class Parent:
    thread_id: str | None
    agent_id: str | None = None
    run_id: str | None = None
    generation: StrictInt | None = None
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


class InvalidLink(LineageConflict):
    """An existing edge cannot be treated as a missing legacy link."""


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
    return _decode(await tx.receipts.get(kind, key), position=position)


def _decode(row: Receipt | None, *, position: int | None) -> Parent | None:
    if row is None:
        return None
    if position is not None and row.position != position:
        raise InvalidLink("parent link belongs to a different position")
    try:
        link = _PARENT.validate_python(row.data)
    except ValidationError:
        raise InvalidLink("invalid parent link data") from None
    if link.generation is not None and (link.generation < 1 or not link.run_id):
        raise InvalidLink("invalid parent generation")
    return link


async def _resolve(
    tx: LockedThread,
    parent: LockedThread | None,
    thread_id: str | None,
    run_id: str | None,
    *,
    scope: str,
    parent_workflows: tuple[str, ...],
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
    if owner and (
        owner != await generations.generation(parent, owner.run_id)
        or (owner.scope and owner.scope != scope)
        or (owner.workflow_id and owner.workflow_id not in parent_workflows)
    ):
        raise LineageConflict("the parent owner cannot supervise this child on this route")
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
    parent_workflows: tuple[str, ...] = (),
    run_id: str | None = None,
    turn_id: str | None = None,
    tool_call_id: str | None = None,
) -> tuple[MessageReceipt, bool]:
    pending = await prepare(tx, settings, message, scope=scope, workflow_id=workflow_id)
    receipt = pending.receipt
    if not pending.rows:
        saved = await read(tx, "parent", receipt.request_id, position=receipt.position)
        if saved is None and (
            parent is not None
            or run_id is not None
            or turn_id is not None
            or tool_call_id is not None
        ):
            raise MessageConflict(receipt)
        if saved and (
            saved.thread_id != settings.parent_thread_id
            or (parent is not None and saved.agent_id != parent.agent_id)
            or (run_id is not None and run_id != saved.run_id)
            or (turn_id is not None and turn_id != saved.turn_id)
            or (tool_call_id is not None and tool_call_id != saved.tool_call_id)
        ):
            raise MessageConflict(receipt)
        return receipt, False

    related = await _resolve(
        tx,
        parent,
        settings.parent_thread_id,
        run_id,
        scope=scope,
        parent_workflows=parent_workflows,
    )
    await _attach(tx, receipt, related, parent=parent, turn_id=turn_id, tool_call_id=tool_call_id)
    return await pending.publish()


async def _attach(
    tx: LockedThread,
    receipt: MessageReceipt,
    related: Parent,
    *,
    parent: LockedThread | None,
    turn_id: str | None,
    tool_call_id: str | None,
) -> None:
    """Attach a new opening while both writers are locked."""
    thread_id = related.thread_id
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

    link = Receipt(
        "parent",
        receipt.request_id,
        _PARENT.dump_python(related, mode="json"),
        position=receipt.position,
    )
    await _check_pending(tx, link, related, parent)
    if thread_id is not None and not related.matches(thread):
        thread.parent_thread_id = thread_id
        thread.parent_turn_id = turn_id
        thread.parent_tool_call_id = tool_call_id
        await tx.threads.update(thread)
    await tx.receipts.put(link)


@runtime_checkable
class _ParentProbe(Protocol):
    async def queued_parents_match(self, link: Receipt, *, state: str) -> bool: ...


async def _check_pending(
    tx: LockedThread, link: Receipt, related: Parent, parent: LockedThread | None
) -> None:
    # Only exact equality to a known valid encoding can prove agreement. Older encodings,
    # damaged positions and automatic continuations all go through the ordered decoder.
    if isinstance(tx.receipts, _ParentProbe):
        if _decode(
            link, position=link.position
        ) == related and await tx.receipts.queued_parents_match(
            link, state=SubmissionState.ACCEPTED
        ):
            return
    pending = await tx.receipts.ordered("inbox", state=SubmissionState.ACCEPTED)
    earlier = [row for row in pending if row.key != link.key]
    parents = await read_many(tx.receipts, "parent", [row.key for row in earlier])
    for row in earlier:
        other = _decode(parents.get(row.key), position=row.position)
        if other is not None and not await _same_delegation(parent, other, related):
            raise LineageConflict("queued work belongs to a different parent")


@dataclass(frozen=True)
class Opening:
    """Only a contiguous prefix with the same parent can share a run."""

    messages: list[InboundMessage]
    parent: Parent | None
    deferred: list[InboundMessage]

    async def may_interleave(
        self, tx: LockedThread, thread: AgentThread, owner: generations.Generation
    ) -> bool:
        if self.deferred:
            return False
        if not any(message.request_id is not None for message in self.messages):
            return True
        active = await read(tx, "lineage", owner.run_id, position=owner.number)
        if active is None and thread.parent_thread_id is not None:
            return False
        return (self.parent or Parent(None)) == (active or Parent(None))


async def partition(tx: LockedThread, batch: list[InboundMessage]) -> Opening:
    # An unread claim can return to the head of an otherwise homogeneous
    # queue after the checks at admission. Keep the entire suffix in order.
    parents = await read_many(
        tx.receipts, "parent", [m.request_id for m in batch if m.request_id is not None]
    )
    first = True
    link = None
    for index, message in enumerate(batch):
        if message.request_id is None:
            continue
        requested = _decode(parents.get(message.request_id), position=message.position)
        if not first and requested != link:
            return Opening(batch[:index], link, batch[index:])
        first, link = False, requested
    return Opening(batch, link, [])


async def assign(tx: LockedThread, owner: generations.Generation, link: Parent | None) -> None:
    """Bind the child generation to its exact opening, even across a workflow restart."""
    if link is not None:
        await tx.receipts.put(
            Receipt(
                "lineage",
                owner.run_id,
                _PARENT.dump_python(link, mode="json"),
                position=owner.number,
            )
        )
