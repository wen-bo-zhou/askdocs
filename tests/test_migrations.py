"""The Alembic migration chain must build the full schema from scratch."""

from pathlib import Path

from alembic import command
from alembic.config import Config
from sqlalchemy import create_engine, inspect, text

PROJECT_ROOT = Path(__file__).resolve().parents[1]

EXPECTED_TABLES = {
    "users",
    "workspaces",
    "memberships",
    "knowledge_bases",
    "documents",
    "chunks",
    "conversations",
    "messages",
    "jobs",
    "query_traces",
}


def _alembic_config(database_url: str) -> Config:
    config = Config(str(PROJECT_ROOT / "alembic.ini"))
    config.set_main_option("script_location", str(PROJECT_ROOT / "migrations"))
    config.set_main_option("sqlalchemy.url", database_url)
    return config


def test_upgrade_head_creates_full_schema(tmp_path) -> None:
    database_url = f"sqlite:///{tmp_path}/migrated.db"
    command.upgrade(_alembic_config(database_url), "head")

    engine = create_engine(database_url)
    try:
        inspector = inspect(engine)
        assert set(inspector.get_table_names()) >= EXPECTED_TABLES
        assert "alembic_version" in inspector.get_table_names()

        uniques = inspector.get_unique_constraints("users")
        assert any(uc["column_names"] == ["email"] for uc in uniques)

        foreign_keys = inspector.get_foreign_keys("chunks")
        assert any(
            fk["referred_table"] == "documents" and fk["options"].get("ondelete") == "CASCADE"
            for fk in foreign_keys
        )

        job_columns = {column["name"] for column in inspector.get_columns("jobs")}
        assert {"locked_by", "locked_at", "run_at", "idempotency_key"} <= job_columns

        chunk_columns = {column["name"] for column in inspector.get_columns("chunks")}
        assert {"embedding", "embedding_model"} <= chunk_columns

        # S08: FTS5 virtual table (plus its sqlite_ shadow tables) and the
        # sync triggers exist after upgrade.
        tables = set(inspector.get_table_names())
        assert "chunks_fts" in tables
        with engine.connect() as connection:
            triggers = {
                row[0]
                for row in connection.execute(
                    text("SELECT name FROM sqlite_master WHERE type = 'trigger'")
                )
            }
            assert {"chunks_fts_ai", "chunks_fts_ad", "chunks_fts_au"} <= triggers
            # Functional check: inserting a chunk must index it via trigger.
            connection.execute(
                text(
                    "INSERT INTO documents (id, knowledge_base_id, filename, content_type,"
                    " size_bytes, sha256, storage_path, status, created_at, updated_at)"
                    " VALUES ('d1', 'kb1', 'f.md', 'text/markdown', 1, 'x', 'p',"
                    " 'READY', '2026-01-01', '2026-01-01')"
                )
            )
            connection.execute(
                text(
                    "INSERT INTO chunks (id, document_id, ordinal, text, token_count,"
                    " chunk_metadata, created_at, updated_at)"
                    " VALUES ('c1', 'd1', 0, 'zebra stripes', 2, '{}', '2026-01-01', '2026-01-01')"
                )
            )
            hits = connection.execute(
                text("SELECT chunk_id FROM chunks_fts WHERE chunks_fts MATCH 'zebra'")
            ).fetchall()
            assert hits == [("c1",)]
            connection.rollback()
    finally:
        engine.dispose()


def test_downgrade_base_removes_schema(tmp_path) -> None:
    database_url = f"sqlite:///{tmp_path}/migrated.db"
    config = _alembic_config(database_url)
    command.upgrade(config, "head")
    command.downgrade(config, "base")

    engine = create_engine(database_url)
    try:
        remaining = set(inspect(engine).get_table_names()) - {"alembic_version"}
        assert remaining == set()
    finally:
        engine.dispose()
