"""Detached observations of related threads. Never reuse one after a write or unlock."""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol, runtime_checkable

from actant.llm.messages import Message
from actant.runtime.checkpoints import current_run_id
from actant.runtime.interfaces.receipts import Receipt
from actant.runtime.interfaces.stores import LockedThread
from actant.runtime.snapshot import ThreadSnapshot, snapshot_of, thread_snapshot, uncertain
from actant.runtime.stores.scope import Identity
from actant.runtime.temporal import generations
from actant.runtime.types.threads import AgentRun, AgentThread

Record = tuple[str, str, str, str]
History = tuple[list[AgentRun], list[Message], bool]


@dataclass(frozen=True)
class ThreadView:
    thread: AgentThread
    runs: list[AgentRun]
    messages: list[Message]
    current_run_id: str | None
    snapshot: ThreadSnapshot


@runtime_checkable
class GroupReader(Protocol):
    async def actors(self, keys: Sequence[Identity]) -> dict[Identity, AgentThread]: ...
    async def records(self, requests: Sequence[Record]) -> dict[Record, Receipt]: ...
    async def histories(self, keys: Sequence[Identity]) -> dict[Identity, History]: ...


@dataclass(frozen=True)
class Head:
    thread: AgentThread
    current: str | None
    owner: generations.Generation | None
    generation: Receipt | None
    detail: Receipt | None

    def verify(self) -> None:
        if self.current:
            generations.require_same(self.owner, generations.decode(self.generation, self.current))


async def read_heads(
    group: GroupReader, keys: Sequence[Identity], detail: str
) -> dict[Identity, Head]:
    """Read current evidence first, then only the generation and detail it names."""
    actors = await group.actors(keys)
    heads = await group.records(
        [
            (*key, kind, name)
            for key in keys
            for kind, name in (("owner", "current"), ("legacy", "cancelled"))
        ]
    )
    owners = {key: generations.decode(heads.get((*key, "owner", "current"))) for key in keys}
    runs = {
        key: owner.run_id
        if owner
        else generations.legacy_id(actors[key], heads.get((*key, "legacy", "cancelled")))
        for key, owner in owners.items()
    }
    records = await group.records(
        [(*key, kind, run) for key, run in runs.items() if run for kind in ("generation", detail)]
    )
    return {
        key: Head(
            actors[key],
            run,
            owners[key],
            records.get((*key, "generation", run)) if run else None,
            records.get((*key, detail, run)) if run else None,
        )
        for key, run in runs.items()
    }


async def thread_views(threads: Sequence[LockedThread]) -> dict[Identity, ThreadView]:
    """Read history and status from one active group, preserving each store's ordering."""
    if not threads:
        return {}
    group = threads[0].group
    keys = [(t.agent_id, t.thread_id) for t in threads]
    if len(set(keys)) != len(keys) or any(t.group is not group for t in threads):
        raise ValueError("thread views require distinct members of one locked group")
    views: dict[Identity, ThreadView] = {}
    if not isinstance(group, GroupReader):
        for key, tx in zip(keys, threads, strict=True):
            views[key] = ThreadView(
                await tx.threads.get(*key),
                await tx.runs.list_for_thread(*key),
                await tx.messages.list_for_thread(*key),
                await current_run_id(tx),
                await thread_snapshot(tx),
            )
        return views

    heads = await read_heads(group, keys, "completion")
    histories = await group.histories(keys)
    for key, tx in zip(keys, threads, strict=True):
        head = heads[key]
        runs, messages, queued = histories[key]
        try:
            head.verify()
        except generations.InvalidGeneration:
            snapshot = uncertain(head.thread, queued)
        else:
            snapshot = await snapshot_of(
                tx, head.thread, queued, head.current, head.owner, head.detail
            )
        views[key] = ThreadView(head.thread, runs, messages, head.current, snapshot)
    return views
