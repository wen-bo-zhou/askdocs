"""chunk embeddings

Revision ID: d5e6f7a8b9c0
Revises: c3d9a1f47b25
Create Date: 2026-11-26 13:00:00.000000

Adds ``embedding``/``embedding_model`` to ``chunks`` for the S07 vector
index. Both are nullable, so chunks written before this migration (and
chunks whose document has not been embedded yet) need no backfill: the
index simply skips NULL embeddings.

``embedding`` is a JSON array of floats under SQLite; the production
pgvector adapter stores the same vector in a ``vector`` column instead.

Plain ADD/DROP COLUMN, valid on both SQLite and PostgreSQL.
"""
from collections.abc import Sequence

from alembic import op
import sqlalchemy as sa


revision: str = 'd5e6f7a8b9c0'
down_revision: str | None = 'c3d9a1f47b25'
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    # none_as_null keeps Python None a real SQL NULL (the JSON default would
    # persist the text "null", defeating IS [NOT] NULL filters).
    op.add_column('chunks', sa.Column('embedding', sa.JSON(none_as_null=True), nullable=True))
    op.add_column('chunks', sa.Column('embedding_model', sa.String(length=200), nullable=True))


def downgrade() -> None:
    op.drop_column('chunks', 'embedding_model')
    op.drop_column('chunks', 'embedding')
