"""Revalidate each path under ordered thread locks before extending a stop."""

from __future__ import annotations

from dataclasses import dataclass, replace
from contextlib import AbstractAsyncContextManager
from typing import Protocol, runtime_checkable
from collections.abc import Awaitable, Callable, Mapping, Sequence

import actant.runtime.admission as admission
import actant.runtime.effects as effects
import actant.runtime.lineage as lineage
import actant.runtime.resources as resources
import actant.runtime.stops as stops
from actant.runtime.interfaces.receipts import Receipt, read_many
from actant.runtime.interfaces.stores import LockedThread, RuntimeStores
import actant.runtime.temporal.generations as generations
from actant.runtime.temporal.types import ApplyThreadCancellationInput
from actant.runtime.types.threads import AgentThread, ThreadStatus
from actant.runtime.views import GroupReader, read_heads
from actant.runtime.stores.scope import Identity


@dataclass(frozen=True)
class Owner:
    agent_id: str
    thread_id: str
    run_id: str | None
    generation: int | None
    status: ThreadStatus
    projection: tuple[str | None, str | None, str | None]
    link: lineage.Parent | None
    execution: tuple[str | None, str | None, str] | None

    @property
    def key(self) -> tuple[str, str]:
        return self.agent_id, self.thread_id


@dataclass(frozen=True)
class Selection:
    owner: Owner | None = None
    stop: stops.Delivery | None = None
    complete: bool = True


async def observe(tx: LockedThread, thread: AgentThread) -> Owner:
    run_id, head = await generations.verified_owner(tx, thread)
    link = (
        await lineage.read(tx, "lineage", run_id, position=head.number if head else None)
        if run_id
        else None
    )
    return _owner(thread, run_id, head, link)


def _owner(
    thread: AgentThread,
    run_id: str | None,
    head: generations.Generation | None,
    link: lineage.Parent | None,
) -> Owner:
    return Owner(
        thread.agent_id,
        thread.id,
        run_id,
        head.number if head else None,
        thread.status,
        (thread.parent_thread_id, thread.parent_turn_id, thread.parent_tool_call_id),
        link,
        (head.workflow_id, head.execution_id, head.scope) if head else None,
    )


async def _matches_path(locked: Mapping[Identity, LockedThread], path: Sequence[Owner]) -> bool:
    """Every edge must still be owned in this withdrawal's transaction."""
    group = locked[path[0].key].group
    if len(path) == 1 or not isinstance(group, GroupReader):
        for node in path:
            if not await matches(locked[node.key], node):
                return False
        return True
    if any(tx.group is not group for tx in locked.values()):
        return False
    try:
        heads = await read_heads(group, [node.key for node in path], "lineage")
        for node in path:
            head = heads[node.key]
            head.verify()
            if head.thread.active_run_id is not None:
                return False
            link = lineage.decode(head.detail, position=head.owner.number if head.owner else None)
            if node != _owner(head.thread, head.current, head.owner, link):
                return False
    except (generations.InvalidGeneration, lineage.InvalidLink):
        return False
    return True


async def matches(tx: LockedThread, owner: Owner) -> bool:
    thread = await tx.threads.get(*owner.key)
    if thread.active_run_id is not None:
        return False
    try:
        return await observe(tx, thread) == owner
    except (generations.InvalidGeneration, lineage.InvalidLink):
        return False


def _same_link(before: AgentThread, after: AgentThread) -> bool:
    return (
        before.parent_thread_id == after.parent_thread_id
        and before.parent_turn_id == after.parent_turn_id
        and before.parent_tool_call_id == after.parent_tool_call_id
    )


async def _withdraw(
    tx: LockedThread,
    thread: AgentThread,
    parent: Owner,
    source: LockedThread,
    *,
    scope: str,
    workflow_id: str,
) -> bool:
    """Disarm only admissions delegated by this parent, including unpolled children."""
    pending = await tx.receipts.ordered("inbox", state=admission.SubmissionState.ACCEPTED)
    complete = True
    links = await read_many(tx.receipts, "parent", [row.key for row in pending])
    for row in pending:
        link = lineage.decode(links.get(row.key), position=row.position)
        if link is None:
            complete = False
            continue
        relation = await lineage.relation(source, parent.run_id, parent.generation, link)
        if relation == lineage.Relation.INDEPENDENT:
            continue
        if (
            relation == lineage.Relation.UNKNOWN
            or not link.matches(thread)
            or row.scope != scope
            or admission.decode(tx, row).receipt.workflow_id != workflow_id
        ):
            complete = False
            continue
        await stops.select(
            tx,
            operation_id="withdraw-" + row.key,
            request_id=row.key,
            scope=scope,
            workflow_id=workflow_id,
        )
    return complete


@runtime_checkable
class _PathLocks(Protocol):
    def path_transactions(
        self, identities: Sequence[Identity]
    ) -> AbstractAsyncContextManager[dict[Identity, LockedThread]]: ...


async def select_child(
    stores: RuntimeStores,
    root: Owner,
    parent: Owner,
    selected: AgentThread,
    *,
    scope: str,
    workflow_id: str,
    unique_parent: bool,
    legacy_id: str | None = None,
    visited: bool = False,
    ancestors: tuple[Owner, ...] = (),
) -> Selection:
    """A naturally completed child can still own active descendants."""
    key = (selected.agent_id, selected.id)
    path = list(dict.fromkeys((root, *ancestors, parent)))
    lock = (
        stores.path_transactions
        if len(path) > 1 and isinstance(stores, _PathLocks)
        else stores.thread_transactions
    )
    async with lock([*(node.key for node in path), key]) as group:
        if not group or not await _matches_path(group, path):
            return Selection(complete=False)
        tx = group[key]
        thread = await tx.threads.get(*key)
        if not _same_link(selected, thread) or thread.parent_thread_id != parent.thread_id:
            return Selection(complete=False)
        complete = await _withdraw(
            tx, thread, parent, group[parent.key], scope=scope, workflow_id=workflow_id
        )
        if visited:
            # The run can belong to a different parent from a queued opening.
            # Examine every edge once, but traverse and stop the run only once.
            return Selection(complete=complete)
        thread = await tx.threads.get(*key)
        child = await observe(tx, thread)
        if child.run_id is None and await tx.receipts.get("sequence", "inbox"):
            return Selection(complete=complete)
        if selected.active_run_id is not None and selected.active_run_id != child.run_id:
            return Selection(complete=False)
        if thread.active_run_id not in (None, child.run_id):
            return Selection(complete=False)
        link = child.link
        if link is not None:
            relation = await lineage.relation(
                group[parent.key], parent.run_id, parent.generation, link
            )
            if relation == lineage.Relation.INDEPENDENT:
                return Selection(complete=complete)
            if relation == lineage.Relation.UNKNOWN or not link.matches(thread):
                return Selection(complete=False)
        elif (
            not unique_parent
            or child.generation is not None
            or thread.active_run_id != selected.active_run_id
            or parent.generation not in (None, 1)
        ):
            # No recorded edge. Never infer a later generation from the newest run row.
            return Selection(complete=False)
        if thread.active_run_id is None:
            if thread.status == ThreadStatus.ACTIVE:
                return Selection(complete=False)
            if child.run_id:
                await tx.receipts.put(Receipt("closing", child.run_id, {}))
            return Selection(child, complete=complete)
        assert child.run_id
        head = await generations.current(tx)
        if head and (head.scope != scope or head.workflow_id not in (workflow_id, legacy_id)):
            return Selection(complete=False)
        operation = "descendant-" + admission.operation_id(*key, child.run_id)
        target = await stops.select(
            tx,
            operation_id=operation,
            request_id=None,
            workflow_id=workflow_id,
            scope=scope,
            legacy_id=legacy_id,
        )
        _, claimed = await stops.claim(tx, target.operation_id, scope=scope)
        return Selection(replace(child, status=ThreadStatus.CANCELLED), claimed, complete)


def _ancestors(parent: Owner, previous: dict[Owner, Owner]) -> tuple[Owner, ...]:
    chain = []
    while parent in previous:
        parent = previous[parent]
        chain.append(parent)
    return tuple(reversed(chain))


async def walk(
    stores: RuntimeStores,
    target: ApplyThreadCancellationInput,
    *,
    scope: str,
    workflow_id: Callable[[str, str], str],
    cancel: Callable[[stops.Delivery], Awaitable[None]],
    legacy_id: Callable[[str, str], str] | None = None,
) -> bool:
    """Visit each identity once. Confirm from the leaves up, including naturally idle parents."""
    async with stores.thread_transaction(target.agent_id, target.thread_id) as tx:
        thread = await tx.threads.get(target.agent_id, target.thread_id)
        try:
            root = await observe(tx, thread)
        except (generations.InvalidGeneration, lineage.InvalidLink):
            return False
        if root.status != ThreadStatus.CANCELLED or root.run_id != target.run_id:
            return False
    seen = {root.key}
    parents = [root]
    previous: dict[Owner, Owner] = {}
    children: dict[Owner, list[Owner]] = {}
    complete: dict[Owner, bool] = {root: True}
    # Appending to this work list gives breadth-first traversal without recursive RPCs.
    for parent in parents:
        children[parent] = []
        candidates = await stores.threads.list_children(parent.thread_id)
        if not candidates:
            continue
        unique = len(await stores.threads.list_named(parent.thread_id)) == 1
        ancestors = _ancestors(parent, previous)
        for snapshot in candidates:
            key = (snapshot.agent_id, snapshot.id)
            try:
                selected = await select_child(
                    stores,
                    root,
                    parent,
                    snapshot,
                    scope=scope,
                    workflow_id=workflow_id(*key),
                    legacy_id=legacy_id(*key) if legacy_id else None,
                    unique_parent=unique,
                    visited=key in seen,
                    ancestors=ancestors,
                )
            except (generations.InvalidGeneration, lineage.InvalidLink):
                # Roll back this edge, including any withdrawals, then try its siblings.
                complete[parent] = False
                continue
            if not selected.complete:
                complete[parent] = False
            child = selected.owner
            if child is None:
                continue
            if selected.stop:
                await cancel(selected.stop)
            async with stores.thread_transaction(*key) as tx:
                if not await matches(tx, child):
                    complete[parent] = False
                    continue
            seen.add(key)
            previous[child] = parent
            complete[child] = True
            parents.append(child)
            children[parent].append(child)

    for node in reversed(parents):
        done = complete[node] and all(complete[c] for c in children[node])
        async with stores.thread_transaction(*node.key) as tx:
            if not await matches(tx, node):
                done = False
            elif node != root and node.status == ThreadStatus.CANCELLED and node.run_id:
                await stops.acknowledge(tx, node.run_id, descendants=done)
                key = "descendant-" + admission.operation_id(*node.key, node.run_id)
                stop = await stops.lookup(tx, key)
                if stop is not None and not stop.terminal:
                    done = False
                if not await resources.cleanup_complete(tx, node.run_id):
                    done = False
            if node != root and node.run_id and await effects.unresolved(tx, node.run_id):
                done = False
        complete[node] = done
    return complete[root]
