"""Set reads bound to the session and identities of one active writer group."""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from typing import TYPE_CHECKING, TypeVar

from sqlalchemy import select, tuple_
from sqlalchemy.orm import selectinload

from actant.runtime.interfaces.receipts import Receipt
from actant.runtime.stores.scope import Identity
from actant.runtime.stores.postgres.bound import BoundView
from actant.runtime.stores.postgres.conversion import (
    message_from_header,
    run_from_row,
    thread_from_row,
)
from actant.runtime.stores.postgres.models import (
    ActantMessageModel,
    ActantReceiptModel,
    ActantRunModel,
    ActantThreadModel,
)
from actant.runtime.types.threads import AgentThread, AgentRun

if TYPE_CHECKING:
    from actant.runtime.views import History, Record


def run_order():
    m = ActantRunModel
    return m.position.desc().nulls_last(), m.created_at.desc(), m.run_id.desc()


def message_order():
    m = ActantMessageModel
    return m.position.asc().nulls_first(), m.created_at, m.message_id


def read_receipt(row: ActantReceiptModel) -> Receipt:
    return Receipt(row.kind, row.key, row.data, row.state, row.position, row.scope, row.ready_at)


_T = TypeVar("_T")


def chunks(items: Sequence[_T]) -> Iterator[Sequence[_T]]:
    # Up to four parameters per identity on the SQLite adapter.
    for index in range(0, len(items), 200):
        yield items[index : index + 200]


class Group:
    def __init__(self, view: BoundView, keys: Sequence[Identity]) -> None:
        self._view = view
        self._keys = frozenset(keys)

    def _check(self, keys: Sequence[Identity]) -> None:
        if not self._keys.issuperset(keys):
            raise ValueError("observation outside the locked group")

    async def actors(self, keys: Sequence[Identity]) -> dict[Identity, AgentThread]:
        self._check(keys)
        actors: dict[Identity, AgentThread] = {}
        async with self._view.use() as session:
            t = ActantThreadModel
            for batch in chunks(keys):
                rows = await session.scalars(
                    select(t)
                    .where(tuple_(t.agent_id, t.thread_id).in_(batch))
                    .execution_options(populate_existing=True)
                )
                actors.update(
                    ((row.agent_id, row.thread_id), thread_from_row(row)) for row in rows
                )
        return actors

    async def records(self, requests: Sequence[Record]) -> dict[Record, Receipt]:
        self._check([(a, t) for a, t, _, _ in requests])
        found: dict[Record, Receipt] = {}
        async with self._view.use() as session:
            r = ActantReceiptModel
            for batch in chunks(requests):
                rows = await session.scalars(
                    select(r)
                    .where(tuple_(r.agent_id, r.thread_id, r.kind, r.key).in_(batch))
                    .execution_options(populate_existing=True)
                )
                for row in rows:
                    found[row.agent_id, row.thread_id, row.kind, row.key] = read_receipt(row)
        return found

    async def thread_run(self, key: Identity, run_id: str) -> tuple[AgentThread, AgentRun | None]:
        self._check([key])
        async with self._view.use() as session:
            t, r = ActantThreadModel, ActantRunModel
            result = await session.execute(
                select(t, r)
                .outerjoin(
                    r,
                    (r.agent_id == t.agent_id)
                    & (r.thread_id == t.thread_id)
                    & (r.run_id == run_id),
                )
                .where(t.agent_id == key[0], t.thread_id == key[1])
                .execution_options(populate_existing=True)
            )
            actor, run = result.one()
            return thread_from_row(actor), run_from_row(run) if run is not None else None

    async def histories(self, keys: Sequence[Identity]) -> dict[Identity, History]:
        self._check(keys)
        result: dict[Identity, History] = {key: ([], [], False) for key in keys}
        async with self._view.use() as session:
            r, m, q = ActantRunModel, ActantMessageModel, ActantReceiptModel
            for batch in chunks(keys):
                runs = await session.scalars(
                    select(r)
                    .where(tuple_(r.agent_id, r.thread_id).in_(batch))
                    .order_by(*run_order())
                    .execution_options(populate_existing=True)
                )
                for run in runs:
                    result[run.agent_id, run.thread_id][0].append(run_from_row(run))
                messages = await session.scalars(
                    select(m)
                    .options(selectinload(m.parts))
                    .where(tuple_(m.agent_id, m.thread_id).in_(batch))
                    .order_by(*message_order())
                    .execution_options(populate_existing=True)
                )
                for msg in messages:
                    result[msg.agent_id, msg.thread_id][1].append(message_from_header(msg))
                pending = await session.execute(
                    select(q.agent_id, q.thread_id)
                    .distinct()
                    .where(
                        tuple_(q.agent_id, q.thread_id).in_(batch),
                        q.kind == "inbox",
                        q.state == "accepted",
                    )
                )
                for agent, thread in pending:
                    key = (agent, thread)
                    result[key] = (*result[key][:2], True)
        return result
