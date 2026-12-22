"""A message has a place in its transcript, or is queued, and may have a sender's key; a
thread names its workers' queue

Revision ID: 3f9a6c0d71be
Revises: 2c17f5c373e8
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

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


def downgrade() -> None:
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
