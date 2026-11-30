"""Alembic environment: migrations run against the same metadata and URL
resolution as the application itself."""

from logging.config import fileConfig

from alembic import context

from askdocs.config import get_settings
from askdocs.db import create_engine_from_url
from askdocs.models import Base

config = context.config

if config.config_file_name is not None:
    # disable_existing_loggers=False is load-bearing: the default (True)
    # permanently silences every already-imported askdocs.* logger for the
    # rest of the process when a migration runs in-process (tests, CLI).
    fileConfig(config.config_file_name, disable_existing_loggers=False)

target_metadata = Base.metadata

# FTS5 virtual tables (and their shadow tables) live in the database but not
# in the ORM metadata by design — see migrations/versions/f6a7b8c9d0e1. Without
# this filter, autogenerate/check would forever want to drop them.
_FTS_TABLE_PREFIX = "chunks_fts"


def _include_object(_object, name, type_, _reflected, _compare_to) -> bool:
    return not (type_ == "table" and name and name.startswith(_FTS_TABLE_PREFIX))


def get_database_url() -> str:
    # Tests override the URL via Config.set_main_option; everyone else gets
    # the application setting (ASKDOCS_DATABASE_URL or its default).
    return config.get_main_option("sqlalchemy.url") or get_settings().database_url


def run_migrations_offline() -> None:
    context.configure(
        url=get_database_url(),
        target_metadata=target_metadata,
        literal_binds=True,
        dialect_opts={"paramstyle": "named"},
        include_object=_include_object,
    )
    with context.begin_transaction():
        context.run_migrations()


def run_migrations_online() -> None:
    connectable = create_engine_from_url(get_database_url())
    try:
        with connectable.connect() as connection:
            context.configure(
                connection=connection,
                target_metadata=target_metadata,
                include_object=_include_object,
            )
            with context.begin_transaction():
                context.run_migrations()
    finally:
        connectable.dispose()


if context.is_offline_mode():
    run_migrations_offline()
else:
    run_migrations_online()
