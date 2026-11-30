"""Database engine and session management.

SQLite is the local-dev default; the same code targets PostgreSQL by changing
``ASKDOCS_DATABASE_URL``. Two SQLite quirks are handled here: the driver does
not enforce foreign keys unless asked per connection, and an in-memory
database needs ``StaticPool`` so every session sees the same database.
"""

from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

from sqlalchemy import create_engine, event, text
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session, sessionmaker
from sqlalchemy.pool import StaticPool

_MEMORY_URLS = {"sqlite://", "sqlite:///:memory:"}


def _enable_sqlite_foreign_keys(dbapi_connection: Any, _connection_record: Any) -> None:
    cursor = dbapi_connection.cursor()
    cursor.execute("PRAGMA foreign_keys=ON")
    cursor.close()


def create_engine_from_url(database_url: str) -> Engine:
    is_sqlite = database_url.startswith("sqlite")
    kwargs: dict[str, Any] = {}
    if is_sqlite:
        kwargs["connect_args"] = {"check_same_thread": False}
        if database_url in _MEMORY_URLS:
            kwargs["poolclass"] = StaticPool
    engine = create_engine(database_url, **kwargs)
    if is_sqlite:
        event.listen(engine, "connect", _enable_sqlite_foreign_keys)
    return engine


class Database:
    """Owns the engine and session factory for one database URL."""

    def __init__(self, database_url: str) -> None:
        self.engine = create_engine_from_url(database_url)
        self.session_factory = sessionmaker(bind=self.engine, expire_on_commit=False)

    def create_all(self) -> None:
        """Create tables straight from metadata — the schema-init path for
        tests and throwaway local databases. Long-lived databases evolve
        through Alembic migrations instead (see ``migrations/``)."""
        from askdocs.models import Base

        Base.metadata.create_all(self.engine)

    @contextmanager
    def session_scope(self) -> Iterator[Session]:
        """Transactional boundary: commit on success, roll back on any error.

        Repositories flush but never commit; callers use this (or a FastAPI
        dependency built on it) to own the transaction.
        """
        session = self.session_factory()
        try:
            yield session
            session.commit()
        except Exception:
            session.rollback()
            raise
        finally:
            session.close()

    def check(self) -> None:
        """Raise if the database is unreachable; used by the readiness probe."""
        with self.engine.connect() as connection:
            connection.execute(text("SELECT 1"))

    def dispose(self) -> None:
        self.engine.dispose()
