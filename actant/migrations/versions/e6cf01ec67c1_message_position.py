"""Add a per-thread order to new transcript rows. Existing history retains its prior order.

Revision ID: e6cf01ec67c1
Revises: 58c735c8432f
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "e6cf01ec67c1"
down_revision: str | None = "58c735c8432f"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.add_column("actant_messages", sa.Column("position", sa.BigInteger(), nullable=True))
    op.create_index(
        "ux_actant_messages_position",
        "actant_messages",
        ["agent_id", "thread_id", "position"],
        unique=True,
    )


def downgrade() -> None:
    op.drop_index("ux_actant_messages_position", table_name="actant_messages")
    op.drop_column("actant_messages", "position")
