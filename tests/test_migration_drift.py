"""Actant's revisions build exactly the schema its SQLAlchemy models describe.

Opt in with ACTANT_TEST_POSTGRES_URL pointing to the disposable local
actant_core_test database. The test applies every revision in a schema of its
own, compares the result with ACTANT_RUNTIME_METADATA, and drops the schema.
"""

from __future__ import annotations

import os
from collections.abc import Iterator
from uuid import uuid4

import pytest
from alembic.autogenerate import compare_metadata
from alembic.operations import Operations
from alembic.runtime.migration import MigrationContext
from alembic.script import ScriptDirectory
from sqlalchemy import create_engine, text
from sqlalchemy.engine import Connection, make_url

from actant.migrations import versions_path
from actant.runtime.stores.postgres import ACTANT_RUNTIME_METADATA
from examples.demo.server.app.database import _upgrade


@pytest.fixture
def postgres_schema() -> Iterator[Connection]:
    raw = os.environ.get("ACTANT_TEST_POSTGRES_URL")
    if not raw:
        pytest.skip("requires disposable ACTANT_TEST_POSTGRES_URL")
    url = make_url(raw)
    if url.host not in {"localhost", "127.0.0.1"} or url.database != "actant_core_test":
        raise ValueError("test requires local actant_core_test database")
    schema = "drift_" + uuid4().hex
    engine = create_engine(url.set(drivername="postgresql+psycopg2"))
    try:
        with engine.begin() as connection:
            connection.execute(text(f'CREATE SCHEMA "{schema}"'))
            connection.execute(text(f'SET search_path TO "{schema}"'))
            yield connection
    finally:
        with engine.begin() as connection:
            connection.execute(text(f'DROP SCHEMA IF EXISTS "{schema}" CASCADE'))
        engine.dispose()


@pytest.mark.parametrize("layout", ["empty", "old", "current", "damaged"])
def test_demo_migrates_existing_volumes(postgres_schema: Connection, layout: str) -> None:
    conn = postgres_schema
    script = ScriptDirectory(str(versions_path().parent), version_locations=[str(versions_path())])
    if layout != "empty":
        # Older demos created the tables but never recorded an Alembic version.
        with Operations.context(MigrationContext.configure(conn)):
            for step in reversed(list(script.walk_revisions("base", "2c17f5c373e8"))):
                step.module.upgrade()
        conn.execute(
            text(
                "INSERT INTO actant_messages (message_id, agent_id, thread_id, role) "
                "VALUES ('m', 'a', 't', 'user')"
            )
        )
        if layout == "current":
            with Operations.context(MigrationContext.configure(conn)):
                for step in reversed(list(script.iterate_revisions("heads", "2c17f5c373e8"))):
                    step.module.upgrade()
        if layout == "damaged":
            conn.execute(text("ALTER TABLE actant_runs DROP COLUMN max_turns"))
            with (
                pytest.raises(RuntimeError, match="Unexpected Actant demo schema"),
                conn.begin_nested(),
            ):
                _upgrade(conn)
            assert conn.scalar(text("SELECT to_regclass('alembic_version')")) is None
            assert conn.scalar(text("SELECT message_id FROM actant_messages")) == "m"
            return

    for _ in range(2):
        _upgrade(conn)
        assert (
            conn.scalar(text("SELECT version_num FROM alembic_version"))
            == script.get_current_head()
        )
        assert conn.scalar(
            text("SELECT count(*) FROM actant_messages WHERE position IS NOT NULL")
        ) == int(layout != "empty")
        assert compare_metadata(MigrationContext.configure(conn), ACTANT_RUNTIME_METADATA) == []


def test_applied_revisions_match_the_models(postgres_schema: Connection) -> None:
    script = ScriptDirectory(str(versions_path().parent), version_locations=[str(versions_path())])
    context = MigrationContext.configure(postgres_schema)
    with Operations.context(context):
        for revision in reversed(list(script.walk_revisions("base", "heads"))):
            revision.module.upgrade()
    assert compare_metadata(context, ACTANT_RUNTIME_METADATA) == []


def test_the_demo_refuses_an_inbox_database(postgres_schema: Connection) -> None:
    ACTANT_RUNTIME_METADATA.create_all(postgres_schema)
    postgres_schema.execute(text("CREATE TABLE actant_receipts (key text)"))
    with pytest.raises(RuntimeError, match="inbox runtime"):
        _upgrade(postgres_schema)
