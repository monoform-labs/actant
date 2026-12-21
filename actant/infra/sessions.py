"""Session boundaries shared by the SQLAlchemy stores."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from contextlib import AsyncExitStack, asynccontextmanager
from threading import Lock

from sqlalchemy.ext.asyncio import AsyncConnection, AsyncEngine, AsyncSession, async_sessionmaker
from sqlalchemy.pool import StaticPool

# Two separate factories may refer to the very same connection.
_in_use: set[object] = set()
_guard = Lock()


def _shared(bind: object) -> object | None:
    if isinstance(bind, (AsyncConnection, AsyncEngine)):
        pool = bind.engine.pool
        if isinstance(pool, StaticPool):
            return pool
        if isinstance(bind, AsyncConnection):
            return bind.sync_connection
    return None


@asynccontextmanager
async def store_session(
    factory: async_sessionmaker[AsyncSession], *, write: bool = False
) -> AsyncIterator[AsyncSession]:
    """Reject overlapping sessions that would see or end each other's transactions."""

    key = _shared(factory.kw.get("bind"))
    if key is None:
        async with factory.begin() if write else factory() as session:
            yield session
        return

    with _guard:
        if key in _in_use:
            raise RuntimeError(
                "shared connection already in use, use thread_transactions or a connection pool"
            )
        _in_use.add(key)
    try:
        stack = AsyncExitStack()
        error: BaseException | None = None
        try:
            session = await stack.enter_async_context(factory())
            if write:
                await stack.enter_async_context(session.begin())
            yield session
        except BaseException as exc:
            error = exc
            raise
        finally:
            await _finish(stack, error)
    finally:
        with _guard:
            _in_use.remove(key)


async def _finish(stack: AsyncExitStack, error: BaseException | None) -> None:
    # SQLAlchemy shields close. Cancelling the caller must not release a
    # borrowed connection while commit, rollback or close is still using it.
    task = asyncio.create_task(
        stack.__aexit__(type(error), error, error.__traceback__)
        if error is not None
        else stack.__aexit__(None, None, None)
    )
    cancelled = None
    while not task.done():
        try:
            await asyncio.shield(task)
        except asyncio.CancelledError as exc:
            cancelled = exc
    task.result()
    if cancelled is not None:
        raise cancelled
