"""Projection writers share the session that acquired the thread locks."""

from __future__ import annotations

from asyncio import CancelledError
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass

from sqlalchemy import func, select
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.engine import Connection
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from actant.runtime.stores.scope import LockOrder, Scope
from actant.runtime.stores.postgres.models import (
    ActantRunModel,
    ActantThreadModel,
    ActantToolCallModel,
)
from actant.runtime.types.threads import ThreadStatus


@dataclass(frozen=True)
class BoundView:
    session: AsyncSession
    key: tuple[str, str]
    scope: Scope

    @asynccontextmanager
    async def use(self, *, write: bool = False) -> AsyncIterator[AsyncSession]:
        self.scope.check()
        try:
            yield self.session
            if write:
                await self.session.flush()
        except BaseException as exc:
            # A handled error can leave part of a multi-statement append staged.
            # Only the outer context may end the transaction, even on rollback.
            if write or isinstance(exc, (SQLAlchemyError, CancelledError)):
                self.scope.close()
            raise


class ProjectionStore:
    def __init__(
        self,
        session_factory: async_sessionmaker[AsyncSession],
        *,
        view: BoundView | None = None,
        order: LockOrder | None = None,
    ) -> None:
        self.session_factory = session_factory
        self._view = view
        self._order = order

    @asynccontextmanager
    async def _session(self, *, write: bool = False) -> AsyncIterator[AsyncSession]:
        if self._view is not None:
            async with self._view.use(write=write) as session:
                yield session
        elif write:
            async with self.session_factory.begin() as session:
                yield session
        else:
            async with self.session_factory() as session:
                yield session

    async def _lock_thread(self, session: AsyncSession, agent_id: str, thread_id: str) -> None:
        if self._view is None:
            if self._order:
                self._order.check(
                    (agent_id, thread_id),
                    single_writer=session.get_bind().dialect.name == "sqlite",
                )
            await lock_thread(session, agent_id, thread_id)
        elif session is not self._view.session or self._view.key != (agent_id, thread_id):
            raise ValueError("cannot write another thread inside a thread transaction")

    async def _lock_record(
        self,
        session: AsyncSession,
        model: type[ActantToolCallModel] | type[ActantRunModel],
        key: str,
    ) -> tuple[str, str] | None:
        """Resolve an indirect writer to its owner, then recheck the identity at the write."""
        identifier = (
            ActantRunModel.run_id if model is ActantRunModel else ActantToolCallModel.tool_call_id
        )
        owner = (
            await session.execute(select(model.agent_id, model.thread_id).where(identifier == key))
        ).one_or_none()
        if owner is None:
            return None
        agent, thread = owner
        await self._lock_thread(session, agent, thread)
        return agent, thread


def _require_transaction(connection: Connection) -> None:
    # Server isolation describes a single statement even when the driver
    # commits each statement. Inspect the checked-out connection, including
    # caller-supplied binds and engine defaults, before the first write.
    driver = connection.connection.dbapi_connection
    if connection.dialect.name == "sqlite":
        autocommit = getattr(driver, "isolation_level", None) is None
    else:
        autocommit = getattr(driver, "autocommit", None) is not False
    if autocommit:
        raise ValueError(
            "Actant projection writes require a transactional driver without AUTOCOMMIT"
        )


async def lock_thread(session: AsyncSession, agent_id: str, thread_id: str) -> None:
    """Serialize appends with the snapshot a compaction or turn is about to publish."""
    await (await session.connection()).run_sync(_require_transaction)
    create = (
        insert(ActantThreadModel)
        .values(agent_id=agent_id, thread_id=thread_id, status=ThreadStatus.IDLE.value)
        .on_conflict_do_nothing()
    )
    if session.get_bind().dialect.name == "sqlite":
        # SQLite ignores FOR UPDATE. Start the write before assigning message timestamps.
        await session.execute(create)
        return
    # A repeatable snapshot taken before waiting for this lock would still miss
    # the other writer's message. Check the actual transaction, including outer binds.
    lock = (
        select(func.current_setting("transaction_isolation"))
        .select_from(ActantThreadModel)
        .where(ActantThreadModel.agent_id == agent_id, ActantThreadModel.thread_id == thread_id)
        .with_for_update()
    )
    isolation = await session.scalar(lock)
    if isolation is None:
        await session.execute(create)
        isolation = await session.scalar(lock)
    if isolation != "read committed":
        raise ValueError("Actant projection writes require PostgreSQL READ COMMITTED")
