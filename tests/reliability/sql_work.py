"""Count executed SQL in one isolated test engine. Never record parameters or text."""

from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from time import perf_counter

from sqlalchemy import event
from sqlalchemy.ext.asyncio import AsyncEngine

from actant.runtime.stores.postgres import SQLAlchemyRuntimeStores


@dataclass
class Work:
    statements: int = 0
    rows: int = 0
    transactions: int = 0
    elapsed_ms: float = 0


@contextmanager
def measure(stores: SQLAlchemyRuntimeStores) -> Iterator[Work]:
    bind = stores.threads.session_factory.kw["bind"]
    assert isinstance(bind, AsyncEngine)
    engine = bind.sync_engine
    result = Work()

    def begin(connection):
        result.transactions += 1

    def count(connection, cursor, statement, parameters, context, many):
        # A driver can send a batch in one trip but still execute the statement N times.
        result.statements += len(parameters) if many else 1
        result.rows += max(0, cursor.rowcount)

    event.listen(engine, "begin", begin)
    event.listen(engine, "after_cursor_execute", count)
    start = perf_counter()
    try:
        yield result
    finally:
        result.elapsed_ms = round((perf_counter() - start) * 1_000, 2)
        event.remove(engine, "after_cursor_execute", count)
        event.remove(engine, "begin", begin)
