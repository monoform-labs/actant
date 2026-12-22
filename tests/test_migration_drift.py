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
from alembic.script import Script, ScriptDirectory
from sqlalchemy import create_engine, text
from sqlalchemy.engine import Connection, make_url
from sqlalchemy.exc import DBAPIError

from actant.migrations import versions_path
from actant.runtime.stores.postgres import ACTANT_RUNTIME_METADATA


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


@pytest.mark.parametrize("layout", ["empty", "old", "partial", "current", "damaged"])
def test_demo_migrates_existing_volumes(postgres_schema: Connection, layout: str) -> None:
    from examples.demo.server.app.database import _upgrade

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
        if layout == "partial":
            ACTANT_RUNTIME_METADATA.create_all(conn)
        if layout == "damaged":
            conn.execute(text("ALTER TABLE actant_runs DROP COLUMN stop_reason"))
            with (
                pytest.raises(RuntimeError, match="Unexpected Actant demo schema"),
                conn.begin_nested(),
            ):
                _upgrade(conn)
            assert conn.scalar(text("SELECT to_regclass('alembic_version')")) is None
            assert conn.scalar(text("SELECT to_regclass('actant_receipts')")) is None
            assert conn.scalar(text("SELECT message_id FROM actant_messages")) == "m"
            return

    for _ in range(2):
        _upgrade(conn)
        assert (
            conn.scalar(text("SELECT version_num FROM alembic_version"))
            == script.get_current_head()
        )
        assert conn.scalar(
            text("SELECT count(*) FROM actant_messages WHERE position IS NULL")
        ) == int(layout != "empty")
        assert compare_metadata(MigrationContext.configure(conn), ACTANT_RUNTIME_METADATA) == []


def test_applied_revisions_match_the_models(postgres_schema: Connection) -> None:
    connection = postgres_schema
    script = ScriptDirectory(str(versions_path().parent), version_locations=[str(versions_path())])
    context = MigrationContext.configure(connection)
    with Operations.context(context):
        for revision in reversed(list(script.walk_revisions("base", "heads"))):
            revision.module.upgrade()
        assert compare_metadata(context, ACTANT_RUNTIME_METADATA) == []
        receipts = script.get_revision("69db1792b415")
        leases = script.get_revision("58c735c8432f")
        messages = script.get_revision("e6cf01ec67c1")
        runs = script.get_revision("962b5b472b9e")
        assert runs is not None
        assert messages is not None
        assert receipts is not None and leases is not None
        runs.module.downgrade()
        messages.module.downgrade()
        leases.module.downgrade()
        receipts.module.downgrade()
        assert connection.scalar(text("SELECT to_regclass('actant_receipts')")) is None
        assert connection.scalar(text("SELECT to_regclass('actant_threads')")) is not None
        receipts.module.upgrade()
        connection.execute(
            text(
                "INSERT INTO actant_sandboxes (sandbox_id, provider_id, spec) "
                "VALUES ('old', 'provider', '{}')"
            )
        )
        leases.module.upgrade()
        connection.execute(
            text(
                "INSERT INTO actant_messages (message_id, agent_id, thread_id, role) "
                "VALUES ('m1', 'a', 't', 'user'), ('m2', 'a', 't', 'user')"
            )
        )
        messages.module.upgrade()
        connection.execute(
            text(
                "INSERT INTO actant_runs (run_id, agent_id, thread_id, status) "
                "VALUES ('r1', 'a', 't', 'idle'), ('r2', 'a', 't', 'failed')"
            )
        )
        runs.module.upgrade()
        assert (
            connection.scalar(text("SELECT count(*) FROM actant_runs WHERE position IS NULL")) == 2
        )
        assert (
            connection.scalar(text("SELECT count(*) FROM actant_messages WHERE position IS NULL"))
            == 2
        )
        assert tuple(
            connection.execute(
                text(
                    "SELECT provider_id, owner_id, lease_id, transition FROM actant_sandboxes WHERE sandbox_id='old'"
                )
            ).one()
        ) == ("provider", None, None, None)
        assert compare_metadata(context, ACTANT_RUNTIME_METADATA) == []
        _protect_runtime_rows(connection, runs, messages, leases, receipts)


def _protect_runtime_rows(
    conn: Connection, runs: Script, messages: Script, leases: Script, receipts: Script
) -> None:
    # A failed downgrade must leave both the field and its evidence intact.
    for step, statement, proof in [
        (
            runs,
            "UPDATE actant_runs SET position=1 WHERE run_id='r1'",
            "SELECT position=1 FROM actant_runs WHERE run_id='r1'",
        ),
        (
            messages,
            "UPDATE actant_messages SET position=1 WHERE message_id='m1'",
            "SELECT position=1 FROM actant_messages WHERE message_id='m1'",
        ),
        *(
            (
                leases,
                f"UPDATE actant_sandboxes SET {field}='set'",
                f"SELECT {field}='set' FROM actant_sandboxes",
            )
            for field in ("lease_id", "owner_id", "transition")
        ),
        (
            receipts,
            "INSERT INTO actant_receipts (agent_id,thread_id,kind,key,position,state,data,scope) VALUES ('a','t','completion','run',1,'pending','{}','worker')",
            "SELECT state='pending' FROM actant_receipts",
        ),
    ]:
        fixture = conn.begin_nested()
        conn.execute(text(statement))
        with pytest.raises(DBAPIError, match="before downgrade"), conn.begin_nested():
            step.module.downgrade()
        assert conn.scalar(text(proof))
        fixture.rollback()


def test_old_sqlite_sandboxes_upgrade_in_place_and_only_once() -> None:
    from actant.runtime.stores.postgres.models import _upgrade_sqlite

    engine = create_engine("sqlite://")
    try:
        with engine.begin() as connection:
            connection.exec_driver_sql(
                "CREATE TABLE actant_sandboxes (sandbox_id TEXT PRIMARY KEY, provider_id TEXT, spec JSON)"
            )
            connection.exec_driver_sql("INSERT INTO actant_sandboxes VALUES ('a', 'b', '{}')")
            connection.exec_driver_sql(
                "CREATE TABLE actant_messages (message_id TEXT PRIMARY KEY, agent_id TEXT, thread_id TEXT)"
            )
            connection.exec_driver_sql("INSERT INTO actant_messages VALUES ('m', 'a', 't')")
            connection.exec_driver_sql(
                "CREATE TABLE actant_runs (run_id TEXT PRIMARY KEY, agent_id TEXT, thread_id TEXT)"
            )
            connection.exec_driver_sql("INSERT INTO actant_runs VALUES ('r', 'a', 't')")
        for _ in range(2):
            with engine.begin() as connection:
                _upgrade_sqlite(connection)
                assert tuple(connection.exec_driver_sql("SELECT * FROM actant_runs").one()) == (
                    "r",
                    "a",
                    "t",
                    None,
                )
                assert tuple(
                    connection.exec_driver_sql("SELECT * FROM actant_messages").one()
                ) == ("m", "a", "t", None)
                assert tuple(
                    connection.exec_driver_sql("SELECT * FROM actant_sandboxes").one()
                ) == ("a", "b", "{}", None, None, None)
    finally:
        engine.dispose()
