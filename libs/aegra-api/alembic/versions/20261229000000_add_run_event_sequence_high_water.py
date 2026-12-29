"""Persist the high-water mark for fallback run event IDs."""

import sqlalchemy as sa

from alembic import op

revision = "dc7128bc0a3e"
down_revision = "c5e9a2f1d7b3"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column(
        "runs",
        sa.Column("event_sequence_high_water", sa.BigInteger(), nullable=False, server_default=sa.text("0")),
        if_not_exists=True,
    )


def downgrade() -> None:
    op.drop_column("runs", "event_sequence_high_water", if_exists=True)
