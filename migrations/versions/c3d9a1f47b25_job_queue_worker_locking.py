"""job queue worker locking

Revision ID: c3d9a1f47b25
Revises: e2a4f8c91b03
Create Date: 2026-11-26 11:00:00.000000

Adds ``locked_by``/``locked_at`` to ``jobs`` so the S05 worker can record
which worker holds a RUNNING job and reclaim it when the lock goes stale
(worker crash recovery). Both columns are nullable, so existing rows need
no backfill: a pre-existing RUNNING row with NULL lock is treated as
orphaned immediately, which is the safe interpretation.

Plain ADD/DROP COLUMN, valid on both SQLite and PostgreSQL.
"""
from collections.abc import Sequence

from alembic import op
import sqlalchemy as sa


revision: str = 'c3d9a1f47b25'
down_revision: str | None = 'e2a4f8c91b03'
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.add_column('jobs', sa.Column('locked_by', sa.String(length=100), nullable=True))
    op.add_column('jobs', sa.Column('locked_at', sa.DateTime(timezone=True), nullable=True))


def downgrade() -> None:
    op.drop_column('jobs', 'locked_at')
    op.drop_column('jobs', 'locked_by')
