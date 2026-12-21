"""Preserve acquisition order on new runs. Keep old rows readable.

Revision ID: 962b5b472b9e
Revises: e6cf01ec67c1
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "962b5b472b9e"
down_revision: str | None = "e6cf01ec67c1"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.add_column("actant_runs", sa.Column("position", sa.BigInteger(), nullable=True))
    op.create_index(
        "ux_actant_runs_position",
        "actant_runs",
        ["agent_id", "thread_id", "position"],
        unique=True,
    )


def downgrade() -> None:
    # Take the DDL lock before reading. A writer may still be committing.
    op.execute("LOCK TABLE actant_runs IN ACCESS EXCLUSIVE MODE")
    op.execute("""
        DO $$
        BEGIN
            IF current_setting('transaction_isolation') NOT IN ('read committed', 'read uncommitted') THEN
                RAISE EXCEPTION 'Require a fresh snapshot before downgrade';
            END IF;
            IF EXISTS (SELECT 1 FROM actant_runs
                       WHERE position IS NOT NULL) THEN
                RAISE EXCEPTION 'Preserve recorded run order before downgrade';
            END IF;
        END $$
    """)
    op.drop_index("ux_actant_runs_position", table_name="actant_runs")
    op.drop_column("actant_runs", "position")
