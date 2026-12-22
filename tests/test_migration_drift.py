"""Actant's revisions build exactly the schema its SQLAlchemy models describe.

Opt in with ACTANT_TEST_POSTGRES_URL pointing to the disposable local
actant_core_test database. The test applies every revision in a schema of its
own, compares the result with ACTANT_RUNTIME_METADATA, and drops the schema.
"""

from __future__ import annotations

import json
import os
from collections.abc import Iterator
from uuid import uuid4

import pytest
from alembic import command
from alembic.autogenerate import compare_metadata
from alembic.operations import Operations
from alembic.runtime.migration import MigrationContext
from alembic.script import Script, ScriptDirectory
from sqlalchemy import create_engine, text
from sqlalchemy.engine import Connection, make_url
from sqlalchemy.exc import DBAPIError

from actant.migrations import versions_path
from actant.runtime.stores.postgres import ACTANT_RUNTIME_METADATA
from examples.demo.server.app.database import _upgrade, migration_config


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
            connection.execute(text(f'DROP SCHEMA IF EXISTS "{schema}_actant_962b" CASCADE'))
        engine.dispose()


@pytest.mark.parametrize("layout", ["empty", "old", "partial", "inbox", "current", "damaged"])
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
        if layout in {"current", "inbox", "partial"}:
            target = {"current": "heads", "inbox": "962b5b472b9e", "partial": "69db1792b415"}[
                layout
            ]
            with Operations.context(MigrationContext.configure(conn)):
                for step in reversed(list(script.iterate_revisions(target, "2c17f5c373e8"))):
                    step.module.upgrade()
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
            text("SELECT count(*) FROM actant_messages WHERE position IS NOT NULL")
        ) == int(layout != "empty")
        assert compare_metadata(MigrationContext.configure(conn), ACTANT_RUNTIME_METADATA) == []


@pytest.fixture
def inbox(postgres_schema: Connection) -> Connection:
    command.upgrade(migration_config(postgres_schema), "962b5b472b9e")
    return postgres_schema


def test_upgrade_preserves_turn_order_keys_and_evidence(inbox: Connection) -> None:
    inbox.exec_driver_sql("""
        INSERT INTO actant_runs (run_id, agent_id, thread_id, status, position)
        VALUES ('r','a','t','idle',7);
        INSERT INTO actant_messages
            (message_id, agent_id, thread_id, turn_id, role, position, created_at)
        VALUES ('z','a','t',NULL,'user',NULL,'2024-01-03'),
               ('b','a','t','n','user',1,'2024-01-02'),
               ('a','a','t','n','user',2,'2024-01-01'),
               ('c','a','t','n','assistant',3,'2024-01-01');
        INSERT INTO actant_receipts (agent_id,thread_id,kind,key,position,state,data,scope)
        VALUES ('a','t','turn','n',1,'answered','{"run_id":"r","requests":["q2","q1"]}','s'),
               ('a','t','inbox','q1',1,'completed','{"message":{"key":"k1"},"receipt":{"turn_id":"n"}}','s'),
               ('a','t','inbox','q2',2,'completed','{"message":{"key":"k2"},"receipt":{"turn_id":"n"}}','s'),
               ('a','t','note','report',1,'recorded','{"message_id":"z"}','s');
        INSERT INTO actant_sandboxes (sandbox_id, provider_id, spec, lease_id)
        VALUES ('sb','provider','{}','lease')
    """)
    config = migration_config(inbox)
    command.upgrade(config, "actant@head")
    command.upgrade(config, "actant@head")
    assert inbox.execute(
        text("SELECT message_id, key, run_id FROM actant_messages ORDER BY position")
    ).all() == [("z", None, None), ("b", "k2", "r"), ("a", "k1", "r"), ("c", None, "r")]
    assert inbox.scalar(text("SELECT nextval('actant_message_position')")) == 5
    assert inbox.scalar(text("SELECT settled_at = updated_at FROM actant_runs"))
    schema = inbox.scalar(text("SELECT current_schema()"))
    assert inbox.scalar(text(f'SELECT count(*) FROM "{schema}_actant_962b".actant_receipts')) == 4
    assert inbox.scalar(text(f'SELECT position FROM "{schema}_actant_962b".run_positions')) == 7
    assert (
        inbox.scalar(text(f'SELECT lease_id FROM "{schema}_actant_962b".sandbox_leases'))
        == "lease"
    )
    assert compare_metadata(MigrationContext.configure(inbox), ACTANT_RUNTIME_METADATA) == []


def _keyed_input(inbox: Connection, state: str, turn_id: str | None) -> None:
    data = {"message": {"key": "k"}, "receipt": {"turn_id": turn_id}}
    inbox.exec_driver_sql(
        """
        INSERT INTO actant_receipts (agent_id,thread_id,kind,key,position,state,data,scope)
        VALUES ('a','t','inbox','q',1,%s,%s,'s')
        """,
        (state, json.dumps(data)),
    )


@pytest.mark.parametrize("state", ["cancelled", "failed", "exhausted"])
def test_unread_terminal_input_stays_in_the_archive(inbox: Connection, state: str) -> None:
    _keyed_input(inbox, state, None)
    _upgrade(inbox)
    assert inbox.scalar(text("SELECT count(*) FROM actant_messages")) == 0
    schema = inbox.scalar(text("SELECT current_schema()"))
    assert inbox.exec_driver_sql(
        f"""SELECT state, data->'message'->>'key' FROM "{schema}_actant_962b".actant_receipts"""
    ).all() == [(state, "k")]


@pytest.mark.parametrize(
    "work",
    [
        "INSERT INTO actant_runs (run_id,agent_id,thread_id,status) VALUES ('r','a','t','active')",
        "INSERT INTO actant_threads (agent_id,thread_id,status,active_run_id) VALUES ('a','t','idle','r')",
        """INSERT INTO actant_tool_calls (tool_call_id,group_id,run_id,agent_id,thread_id,
        turn_id,turn_index,name,status) VALUES ('c','g','r','a','t','n',0,'ask','waiting')""",
        """INSERT INTO actant_sandboxes (sandbox_id,provider_id,spec,owner_id)
        VALUES ('s','p','{}','owner')""",
        *[
            f"""INSERT INTO actant_receipts (agent_id,thread_id,kind,key,position,state,data,scope)
        VALUES ('a','t','{kind}','q',1,'{state}','{{}}','s')"""
            for kind, state in [
                ("inbox", "accepted"),
                ("inbox", "held"),
                ("note", "pending"),
                ("note", "admitted"),
                ("completion", "pending"),
                ("effect", "unresolved"),
                ("stop", "requested"),
                ("stop_notice", "pending"),
            ]
        ],
    ],
)
def test_no_unfinished_work_is_implicitly_cancelled_or_archived(
    inbox: Connection, work: str
) -> None:
    inbox.exec_driver_sql(work)
    with pytest.raises(DBAPIError, match="Drain the old Actant runtime"), inbox.begin_nested():
        _upgrade(inbox)
    assert inbox.scalar(text("SELECT version_num FROM alembic_version")) == "962b5b472b9e"
    assert inbox.scalar(text("SELECT to_regclass('actant_message_position')")) is None


@pytest.mark.parametrize(
    "state,turn", [("completed", None), ("cancelled", "n"), ("failed", "n"), ("exhausted", "n")]
)
def test_an_unmatched_request_key_rolls_back_the_conversion(
    inbox: Connection, state: str, turn: str | None
) -> None:
    inbox.exec_driver_sql("""
        INSERT INTO actant_messages (message_id,agent_id,thread_id,role,position)
            VALUES ('m','a','t','user',42)
    """)
    _keyed_input(inbox, state, turn)
    with pytest.raises(DBAPIError, match="Cannot match an inbox key"), inbox.begin_nested():
        _upgrade(inbox)
    assert inbox.scalar(text("SELECT position FROM actant_messages")) == 42
    assert inbox.scalar(text("SELECT count(*) FROM actant_receipts")) == 1
    assert inbox.scalar(text("SELECT version_num FROM alembic_version")) == "962b5b472b9e"


def test_only_the_demo_can_retire_a_confirmed_notice_with_no_listener(inbox: Connection) -> None:
    inbox.exec_driver_sql("""
        INSERT INTO actant_receipts (agent_id,thread_id,kind,key,position,state,data,scope)
        VALUES ('a','t','stop','s',1,'confirmed',
            '{"state":"confirmed","cleanup_complete":true,"descendants_complete":true,"unresolved_calls":[]}', 'demo');
        INSERT INTO actant_receipts (agent_id,thread_id,kind,key,position,state,data,scope,ready_at)
        SELECT agent_id,thread_id,'stop_notice',key,position,'pending',
               jsonb_build_object('event',data),scope,1 FROM actant_receipts
    """)
    with pytest.raises(DBAPIError, match="pending receipts 1"), inbox.begin_nested():
        command.upgrade(migration_config(inbox), "actant@head")
    _upgrade(inbox)
    schema = inbox.scalar(text("SELECT current_schema()"))
    assert (
        inbox.scalar(
            text(
                f"""SELECT state FROM "{schema}_actant_962b".actant_receipts WHERE kind='stop_notice'"""
            )
        )
        == "archived"
    )


def test_applied_revisions_match_the_models(postgres_schema: Connection) -> None:
    connection = postgres_schema
    script = ScriptDirectory(str(versions_path().parent), version_locations=[str(versions_path())])
    context = MigrationContext.configure(connection)
    with Operations.context(context):
        for revision in reversed(list(script.walk_revisions("base", "962b5b472b9e"))):
            revision.module.upgrade()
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
        _protect_runtime_rows(connection, runs, messages, leases, receipts)
        rebuild = script.get_revision("3f9a6c0d71be")
        assert rebuild is not None
        rebuild.module.upgrade()
        assert compare_metadata(context, ACTANT_RUNTIME_METADATA) == []
        with pytest.raises(RuntimeError, match="pre-upgrade backup"):
            rebuild.module.downgrade()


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
