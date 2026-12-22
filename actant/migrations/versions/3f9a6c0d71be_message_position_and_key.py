"""Move a drained inbox to the message queue without replaying old work.

Revision ID: 3f9a6c0d71be
Revises: 962b5b472b9e
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects.postgresql import JSONB

revision: str = "3f9a6c0d71be"
down_revision: str | None = "962b5b472b9e"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

_TABLE = "actant_messages"
_THREAD = ["agent_id", "thread_id"]


def _require_drained() -> None:
    # Run offline. Take the locks before checking for obligations, so a concurrent
    # acceptance cannot land between the check and the conversion.
    op.execute("""
        LOCK TABLE actant_threads, actant_runs, actant_messages, actant_message_parts,
                   actant_tool_calls, actant_receipts, actant_sandboxes
        IN ACCESS EXCLUSIVE MODE NOWAIT
    """)
    op.execute("""
        DO $$
        DECLARE
            running bigint;
            threads bigint;
            tools bigint;
            pending bigint;
            sandboxes bigint;
        BEGIN
            IF current_setting('transaction_isolation') NOT IN ('read committed', 'read uncommitted') THEN
                RAISE EXCEPTION 'Require a fresh snapshot for the Actant upgrade';
            END IF;
            SELECT count(*) INTO running FROM actant_runs WHERE status = 'active';
            SELECT count(*) INTO threads FROM actant_threads
                WHERE status = 'active' OR active_run_id IS NOT NULL;
            SELECT count(*) INTO tools FROM actant_tool_calls
                WHERE status IN ('requested', 'running', 'waiting');
            SELECT count(*) INTO pending FROM actant_receipts
                WHERE ready_at IS NOT NULL
                OR (kind = 'inbox' AND state NOT IN ('completed', 'exhausted', 'cancelled', 'failed'))
                OR (kind = 'note' AND state <> 'recorded')
                OR (kind = 'effect' AND state NOT IN ('completed', 'failed', 'reconciled'))
                OR (kind = 'stop' AND state NOT IN ('confirmed', 'already_finished'))
                OR (kind IN ('completion', 'stop_notice') AND state = 'pending');
            SELECT count(*) INTO sandboxes FROM actant_sandboxes
                WHERE owner_id IS NOT NULL OR transition IS NOT NULL;
            IF running + threads + tools + pending + sandboxes <> 0 THEN
                RAISE EXCEPTION 'Drain the old Actant runtime first. Active runs %, threads %, open tools %, pending receipts %, owned or changing sandboxes %',
                    running, threads, tools, pending, sandboxes;
            END IF;
        END $$
    """)


def _transcript() -> None:
    # NULL used to mean history from before per-thread positions. In the
    # new model it means waiting for a worker. Keep the exact old read order.
    op.drop_index("ux_actant_messages_position", _TABLE)
    op.execute("CREATE SEQUENCE actant_message_position")
    op.execute(
        "UPDATE actant_messages m SET position = o.n FROM ("
        "SELECT message_id, row_number() OVER (ORDER BY agent_id, thread_id, "
        "position NULLS FIRST, created_at, message_id) AS n "
        "FROM actant_messages) o WHERE m.message_id = o.message_id"
    )
    op.execute(
        "SELECT setval('actant_message_position', "
        "(SELECT COALESCE(max(position), 0) + 1 FROM actant_messages), false)"
    )
    op.add_column(_TABLE, sa.Column("key", sa.Text(), nullable=True))
    op.add_column(_TABLE, sa.Column("run_id", sa.Text(), nullable=True))
    op.execute("""
        UPDATE actant_messages m SET run_id = t.data->>'run_id'
        FROM actant_receipts t
        WHERE t.kind = 'turn' AND t.agent_id = m.agent_id AND t.thread_id = m.thread_id
            AND t.key = m.turn_id
    """)
    # One turn can consume multiple requests. Its ordered request IDs
    # correspond to the user prefix stored by the old turn writer.
    op.execute("""
        WITH inputs AS (
            SELECT message_id, agent_id, thread_id, turn_id,
                   (row_number() OVER (PARTITION BY agent_id, thread_id, turn_id
                                       ORDER BY position) - 1)::int AS ordinal
            FROM actant_messages
            WHERE role = 'user' AND kind = 'message' AND turn_id IS NOT NULL
        )
        UPDATE actant_messages m SET key = i.data #>> '{message,key}'
        FROM inputs u
        JOIN actant_receipts t ON t.kind = 'turn' AND t.agent_id = u.agent_id
            AND t.thread_id = u.thread_id AND t.key = u.turn_id
        JOIN actant_receipts i ON i.kind = 'inbox' AND i.agent_id = u.agent_id
            AND i.thread_id = u.thread_id AND i.key = t.data->'requests'->>u.ordinal
            AND i.data #>> '{receipt,turn_id}' = u.turn_id
        WHERE u.message_id = m.message_id AND i.data #>> '{message,key}' IS NOT NULL
    """)
    op.drop_index("ix_actant_messages_thread_kind", _TABLE)
    op.create_index("ix_actant_messages_position", _TABLE, [*_THREAD, "position"], unique=True)
    op.create_index("ix_actant_messages_key", _TABLE, [*_THREAD, "key"], unique=True)
    op.execute("""
        DO $$
        BEGIN
            IF EXISTS (
                SELECT 1 FROM actant_receipts i
                WHERE i.kind = 'inbox' AND i.data #>> '{message,key}' IS NOT NULL
                -- Only a turn that read the input wrote a user message. Completion requires one.
                AND (i.state = 'completed' OR i.data #>> '{receipt,turn_id}' IS NOT NULL)
                AND NOT EXISTS (
                    SELECT 1 FROM actant_messages m
                    WHERE m.agent_id = i.agent_id AND m.thread_id = i.thread_id
                    AND m.key = i.data #>> '{message,key}'
                )
            ) THEN
                RAISE EXCEPTION 'Cannot match an inbox key to its user message. Check turn receipts before upgrading';
            END IF;
        END $$
    """)
    op.create_index(
        "ix_actant_messages_queued",
        _TABLE,
        ["created_at"],
        postgresql_where=sa.text("position IS NULL"),
    )


def _archive() -> None:
    # Keep the decisions and retired fields outside the live schema. No runtime
    # reads these. Empty databases need neither an archive nor CREATE SCHEMA.
    op.execute("""
        DO $$
        DECLARE archive text := current_schema() || '_actant_962b';
        BEGIN
            IF EXISTS (SELECT FROM actant_receipts)
               OR EXISTS (SELECT FROM actant_runs WHERE position IS NOT NULL)
               OR EXISTS (SELECT FROM actant_sandboxes WHERE lease_id IS NOT NULL) THEN
                IF octet_length(archive) > 63 THEN
                    RAISE EXCEPTION 'Schema name too long for the Actant archive';
                END IF;
                EXECUTE format('CREATE SCHEMA %I', archive);
                EXECUTE format('ALTER TABLE actant_receipts SET SCHEMA %I', archive);
                EXECUTE format('CREATE TABLE %I.run_positions AS
                    SELECT run_id, position FROM actant_runs WHERE position IS NOT NULL', archive);
                EXECUTE format('CREATE TABLE %I.sandbox_leases AS
                    SELECT sandbox_id, lease_id FROM actant_sandboxes WHERE lease_id IS NOT NULL', archive);
            ELSE
                DROP TABLE actant_receipts;
            END IF;
        END $$
    """)
    op.drop_index("ux_actant_runs_position", "actant_runs")
    op.drop_column("actant_runs", "position")
    for name in ("owner_id", "lease_id", "transition"):
        op.drop_column("actant_sandboxes", name)


def upgrade() -> None:
    _require_drained()
    _transcript()
    _archive()
    op.add_column("actant_tool_calls", sa.Column("resolution", JSONB(), nullable=True))
    op.add_column("actant_threads", sa.Column("task_queue", sa.Text(), nullable=True))
    op.add_column("actant_threads", sa.Column("parent_run_id", sa.Text(), nullable=True))
    op.alter_column("actant_sandboxes", "provider_id", nullable=True)
    op.add_column("actant_runs", sa.Column("settled_at", sa.DateTime(timezone=True)))
    op.execute("UPDATE actant_runs SET settled_at = updated_at")
    op.create_index(
        "ix_actant_runs_open",
        "actant_runs",
        _THREAD,
        unique=True,
        postgresql_where=sa.text("status = 'active'"),
    )
    op.create_index(
        "ix_actant_runs_unsettled",
        "actant_runs",
        ["updated_at"],
        postgresql_where=sa.text("settled_at IS NULL"),
    )


def downgrade() -> None:
    raise RuntimeError("One-way Actant upgrade. Restore the pre-upgrade backup to roll back.")
