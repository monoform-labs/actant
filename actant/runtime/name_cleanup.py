"""Compatibility for application hooks which receive only a thread name."""

from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from dataclasses import asdict, dataclass, field, replace
from typing import Literal
from uuid import uuid4

from pydantic import TypeAdapter

from actant.infra.sandbox.base import SandboxSpec
from actant.infra.sandbox.store import SandboxRecord
from actant.runtime.interfaces.receipts import Receipt
from actant.runtime.evidence import require_reference
from actant.runtime.interfaces.stores import LockedThread, RuntimeStores
from actant.runtime.temporal.generations import latest_run_id
from actant.runtime.types.threads import ThreadStatus

Action = Literal["children", "workspace"]
_KIND = "name_cleanup"


@dataclass(frozen=True)
class NameCleanup:
    """One outstanding name-only callback. The token identifies its only issuance."""

    agent_id: str
    thread_id: str
    run_id: str
    action: Action
    token: str
    evidence: str | None = field(default=None, compare=False)

    @property
    def key(self) -> str:
        return f"{self.action}:{self.run_id}"


_CLEANUP = TypeAdapter(NameCleanup)


def _read(tx: LockedThread, row: Receipt) -> NameCleanup:
    try:
        work = _CLEANUP.validate_python(row.data)
    except ValueError:
        raise ValueError("invalid name cleanup") from None
    if (
        not all(isinstance(value, str) and value for value in (work.run_id, work.token))
        or len(work.token) != 32
        or row.state not in ("invoking", "refused", "done")
        or row.key != work.key
        or (work.agent_id, work.thread_id) != (tx.agent_id, tx.thread_id)
    ):
        raise ValueError("inconsistent name cleanup")
    return work


async def pending_name_cleanups(
    stores: RuntimeStores, agent_id: str, thread_id: str
) -> tuple[NameCleanup, ...]:
    """Read compatibility callbacks awaiting independent verification."""
    try:
        await stores.threads.get(agent_id, thread_id)
    except KeyError:
        return ()
    async with stores.thread_transaction(agent_id, thread_id) as tx:
        rows = [*await pending(tx), *await tx.receipts.ordered(_KIND, state="refused")]
        return tuple(_read(tx, row) for row in rows)


async def attest(stores: RuntimeStores, work: NameCleanup, evidence: str) -> Receipt:
    """Persist the operator decision before a separate reservation can be removed."""
    require_reference(evidence)
    async with stores.thread_transaction(work.agent_id, work.thread_id) as tx:
        row = await tx.receipts.get(_KIND, work.key)
        if not row or (saved := _read(tx, row)) != work:
            raise KeyError(work.run_id)
        if saved.evidence is not None:
            if saved.evidence != evidence:
                raise ValueError("the recorded cleanup evidence is immutable")
            return row
        if row.state not in ("invoking", "refused") or not await tx.receipts.get(
            "closing", work.run_id
        ):
            raise ValueError("only unresolved cleanup can be reconciled")
        proof = replace(row, data=asdict(replace(saved, evidence=evidence)))
        await tx.receipts.put(proof)
        return proof


@asynccontextmanager
async def opening(
    stores: RuntimeStores, agent: str, thread: str
) -> AsyncIterator[LockedThread | None]:
    """The initial start lookup already committed this agent's thread.

    A name-only callback can no longer start on another agent after that
    commit. Lock all earlier candidates while checking for callbacks that
    were already issued. Hold those locks only through the opening write.
    """
    key = agent, thread
    keys = {(item.agent_id, thread) for item in await stores.threads.list_named(thread)}
    keys.add(key)
    if len(keys) == 1:
        async with stores.thread_transaction(*key) as tx:
            yield None if await pending(tx) else tx
        return
    async with stores.thread_transactions(sorted(keys)) as group:
        for tx in group.values():
            if await pending(tx):
                yield None
                return
        yield group[key]


async def pending(tx: LockedThread) -> list[Receipt]:
    return await tx.receipts.ordered(_KIND, state="invoking")


def reservation(thread: str, token: str) -> SandboxRecord:
    """A name-only callback has no provider ID. Exclude independent openers as well."""
    return SandboxRecord(
        thread, "", SandboxSpec(backend="legacy"), lease_id=token, transition="legacy_close"
    )


async def workspace_state(tx: LockedThread, run_id: str) -> str | None:
    row = await tx.receipts.get(_KIND, f"workspace:{run_id}")
    return row.state if row else None


async def invoke(
    stores: RuntimeStores,
    agent: str,
    thread: str,
    run_id: str | None,
    action: Action,
    callback: Callable[[str], Awaitable[None]],
) -> bool:
    """At most one issuance per operation, without holding a lock over user code."""
    if not run_id:
        return False
    key = f"{action}:{run_id}"
    async with stores.thread_transaction(agent, thread) as tx:
        previous = await tx.receipts.get(_KIND, key)
        if previous:
            return previous.state == "done"
        current = await tx.threads.get(agent, thread)
        if (
            current.status != ThreadStatus.CANCELLED
            or current.active_run_id
            or await latest_run_id(tx, current) != run_id
            or not await tx.receipts.get("closing", run_id)
        ):
            return False
        token = uuid4().hex
        attempt = Receipt(
            _KIND,
            key,
            asdict(NameCleanup(agent, thread, run_id, action, token)),
            state="invoking",
        )
        if len(await tx.threads.list_named(thread)) != 1:
            await tx.receipts.put(replace(attempt, state="refused"))
            return False
        await tx.receipts.put(attempt)

    held = reservation(thread, token) if action == "workspace" else None
    if held and not await stores.sandboxes.exchange(None, held):
        # Another owner appeared. Never act by name now.
        async with stores.thread_transaction(agent, thread) as tx:
            if await tx.receipts.get(_KIND, key) == attempt:
                await tx.receipts.put(replace(attempt, state="refused"))
        return False

    await callback(thread)

    if held and not await stores.sandboxes.forget_if(held):
        return False

    async with stores.thread_transaction(agent, thread) as tx:
        saved = await tx.receipts.get(_KIND, key)
        if saved != attempt:
            return bool(saved and saved.state == "done")
        await tx.receipts.put(replace(attempt, state="done"))
    return True
