"""chunk full-text search (FTS5)

Revision ID: f6a7b8c9d0e1
Revises: d5e6f7a8b9c0
Create Date: 2026-11-26 16:30:00.000000

Adds the ``chunks_fts`` FTS5 virtual table and the triggers that keep it in
lockstep with ``chunks`` for S08 hybrid retrieval. Existing chunk rows are
backfilled after the triggers are installed (triggers only cover future
writes); the search itself filters ``documents.status = READY`` at query time,
so backfilling every chunk — including not-yet-embedded ones — is safe.

This DDL is SQLite-only by design: FTS5 does not exist on PostgreSQL, where
production runs Elasticsearch/OpenSearch behind the same ``FullTextIndex``
interface instead (askdocs.retrieval). The model-side after_create listener in
askdocs.models.knowledge issues the same statements for create_all databases
(tests, scratch DBs).
"""
from collections.abc import Sequence

from alembic import op


revision: str = 'f6a7b8c9d0e1'
down_revision: str | None = 'd5e6f7a8b9c0'
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

_CREATE_FTS = (
    "CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts "
    "USING fts5(chunk_id UNINDEXED, text)"
)
_CREATE_AI = """
CREATE TRIGGER IF NOT EXISTS chunks_fts_ai AFTER INSERT ON chunks BEGIN
    INSERT INTO chunks_fts (chunk_id, text) VALUES (new.id, new.text);
END
"""
_CREATE_AD = """
CREATE TRIGGER IF NOT EXISTS chunks_fts_ad AFTER DELETE ON chunks BEGIN
    DELETE FROM chunks_fts WHERE chunk_id = old.id;
END
"""
_CREATE_AU = """
CREATE TRIGGER IF NOT EXISTS chunks_fts_au AFTER UPDATE OF text ON chunks BEGIN
    DELETE FROM chunks_fts WHERE chunk_id = old.id;
    INSERT INTO chunks_fts (chunk_id, text) VALUES (new.id, new.text);
END
"""


def upgrade() -> None:
    # FTS5 is SQLite-only; on PostgreSQL full-text search lives in
    # Elasticsearch/OpenSearch behind the FullTextIndex interface, so there is
    # nothing to create. The model-side after_create listener guards the same
    # way for create_all databases.
    if op.get_bind().dialect.name != "sqlite":
        return
    op.execute(_CREATE_FTS)
    op.execute(_CREATE_AI)
    op.execute(_CREATE_AD)
    op.execute(_CREATE_AU)
    # Index rows that predate the triggers.
    op.execute("INSERT INTO chunks_fts (chunk_id, text) SELECT id, text FROM chunks")


def downgrade() -> None:
    if op.get_bind().dialect.name != "sqlite":
        return
    op.execute("DROP TRIGGER IF EXISTS chunks_fts_au")
    op.execute("DROP TRIGGER IF EXISTS chunks_fts_ad")
    op.execute("DROP TRIGGER IF EXISTS chunks_fts_ai")
    op.execute("DROP TABLE IF EXISTS chunks_fts")
