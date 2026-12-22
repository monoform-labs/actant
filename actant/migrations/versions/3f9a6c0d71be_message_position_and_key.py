"""A message has a place in its transcript, or is queued, and may have a sender's key; a
thread names its workers' queue and the run it works for; a run says when nothing more is owed
for it; a sandbox is recorded before it is open

Revision ID: 3f9a6c0d71be
Revises: 2c17f5c373e8
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects.postgresql import JSONB

revision: str = "3f9a6c0d71be"
down_revision: str | None = "2c17f5c373e8"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

_TABLE = "actant_messages"
_THREAD = ["agent_id", "thread_id"]


def upgrade() -> None:
    op.execute("CREATE SEQUENCE actant_message_position")
    op.add_column(_TABLE, sa.Column("position", sa.BigInteger(), nullable=True))
    op.add_column(_TABLE, sa.Column("key", sa.Text(), nullable=True))
    op.add_column(_TABLE, sa.Column("run_id", sa.Text(), nullable=True))
    op.add_column("actant_tool_calls", sa.Column("resolution", JSONB(), nullable=True))
    op.execute(
        "UPDATE actant_messages m SET position = o.n FROM ("
        "SELECT message_id, row_number() OVER (ORDER BY created_at, message_id) AS n "
        "FROM actant_messages) o WHERE m.message_id = o.message_id"
    )
    op.execute(
        "SELECT setval('actant_message_position', "
        "(SELECT COALESCE(max(position), 0) + 1 FROM actant_messages), false)"
    )
    op.drop_index("ix_actant_messages_thread_kind", _TABLE)
    op.create_index("ix_actant_messages_position", _TABLE, [*_THREAD, "position"], unique=True)
    op.create_index("ix_actant_messages_key", _TABLE, [*_THREAD, "key"], unique=True)
    op.create_index(
        "ix_actant_messages_queued",
        _TABLE,
        ["created_at"],
        postgresql_where=sa.text("position IS NULL"),
    )
    op.add_column("actant_threads", sa.Column("task_queue", sa.Text(), nullable=True))
    op.add_column("actant_threads", sa.Column("parent_run_id", sa.Text(), nullable=True))
    op.alter_column("actant_sandboxes", "provider_id", nullable=True)
    op.add_column("actant_runs", sa.Column("settled_at", sa.DateTime(timezone=True)))
    # Threads finish before this upgrade: a run still open was abandoned, long ago perhaps.
    op.execute(
        "UPDATE actant_runs SET status = 'failed', stop_reason = 'abandoned before an upgrade' "
        "WHERE status = 'active'"
    )
    op.execute(
        "UPDATE actant_threads SET status = 'failed', active_run_id = NULL "
        "WHERE active_run_id IS NOT NULL"
    )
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
    op.drop_index("ix_actant_runs_open", "actant_runs")
    op.drop_column("actant_tool_calls", "resolution")
    op.drop_column(_TABLE, "run_id")
    op.drop_index("ix_actant_runs_unsettled", "actant_runs")
    op.drop_column("actant_runs", "settled_at")
    op.execute("DELETE FROM actant_sandboxes WHERE provider_id IS NULL")
    op.alter_column("actant_sandboxes", "provider_id", nullable=False)
    op.drop_column("actant_threads", "parent_run_id")
    op.drop_column("actant_threads", "task_queue")
    op.drop_index("ix_actant_messages_queued", _TABLE)
    op.drop_index("ix_actant_messages_key", _TABLE)
    op.drop_index("ix_actant_messages_position", _TABLE)
    op.create_index(
        "ix_actant_messages_thread_kind", _TABLE, [*_THREAD, "kind", "created_at", "message_id"]
    )
    op.drop_column(_TABLE, "key")
    op.drop_column(_TABLE, "position")
    op.execute("DROP SEQUENCE actant_message_position")
