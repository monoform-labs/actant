"""Persist a sandbox owner, allocation and unfinished transition.

Revision ID: 58c735c8432f
Revises: 69db1792b415
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "58c735c8432f"
down_revision: str | None = "69db1792b415"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    for name in ("owner_id", "lease_id", "transition"):
        op.add_column("actant_sandboxes", sa.Column(name, sa.Text(), nullable=True))


def downgrade() -> None:
    for name in ("transition", "lease_id", "owner_id"):
        op.drop_column("actant_sandboxes", name)
