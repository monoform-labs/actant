"""Thread-owned decisions and delivery obligations.

Revision ID: 69db1792b415
Revises: 2c17f5c373e8
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision: str = "69db1792b415"
down_revision: str | None = "2c17f5c373e8"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.create_table(
        "actant_receipts",
        sa.Column("agent_id", sa.Text(), primary_key=True),
        sa.Column("thread_id", sa.Text(), primary_key=True),
        sa.Column("kind", sa.Text(), primary_key=True),
        sa.Column("key", sa.Text(), primary_key=True),
        sa.Column("position", sa.BigInteger(), nullable=False),
        sa.Column("state", sa.Text(), nullable=False),
        sa.Column("data", postgresql.JSONB(), nullable=False),
        sa.Column("scope", sa.Text(), nullable=False),
        sa.Column("ready_at", sa.Double(), nullable=True),
    )
    op.create_index(
        "ix_actant_receipts_order",
        "actant_receipts",
        ["agent_id", "thread_id", "kind", "state", "position"],
    )
    op.create_index("ix_actant_receipts_due", "actant_receipts", ["kind", "scope", "ready_at"])


def downgrade() -> None:
    # Take the DDL lock before reading. A writer may still be committing.
    op.execute("LOCK TABLE actant_receipts IN ACCESS EXCLUSIVE MODE")
    op.execute("""
        DO $$
        BEGIN
            IF current_setting('transaction_isolation') NOT IN ('read committed', 'read uncommitted') THEN
                RAISE EXCEPTION 'Require a fresh snapshot before downgrade';
            END IF;
            IF EXISTS (SELECT 1 FROM actant_receipts) THEN
                RAISE EXCEPTION 'Preserve durable decisions and pending delivery records before downgrade';
            END IF;
        END $$
    """)
    op.drop_table("actant_receipts")
