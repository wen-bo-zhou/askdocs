"""document lifecycle state machine

Revision ID: e2a4f8c91b03
Revises: b7be1871d115
Create Date: 2026-11-26 09:30:00.000000

Replaces the S02 status set (PENDING/PROCESSING/INDEXED/FAILED) with the S04
lifecycle (UPLOADED/PROCESSING/READY/FAILED/RETRYING). Existing rows are
remapped inside the INSERT..SELECT that copies them into the rebuilt table:
the old CHECK constraint is still in force on the source table, so values
must be translated as they cross, not updated in place beforehand.

The table is rebuilt column-for-column (same PK, unique, and FK constraints)
because neither SQLite nor PostgreSQL can replace a CHECK constraint in
place. Every statement used is plain DDL/DML, valid on both dialects.
"""
from collections.abc import Sequence

from alembic import op
import sqlalchemy as sa


revision: str = 'e2a4f8c91b03'
down_revision: str | None = 'b7be1871d115'
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

_NEW_ENUM = sa.Enum(
    'UPLOADED', 'PROCESSING', 'READY', 'FAILED', 'RETRYING',
    name='documentstatus', native_enum=False, create_constraint=True, length=32,
)
_OLD_ENUM = sa.Enum(
    'PENDING', 'PROCESSING', 'INDEXED', 'FAILED',
    name='documentstatus', native_enum=False, create_constraint=True, length=32,
)

# Statuses whose value changes across the migration; everything else copies
# through unchanged (PROCESSING and FAILED exist in both lifecycles).
_UPGRADE_STATUS_MAP = {'PENDING': 'UPLOADED', 'INDEXED': 'READY'}
_DOWNGRADE_STATUS_MAP = {'UPLOADED': 'PENDING', 'RETRYING': 'PENDING', 'READY': 'INDEXED'}


def _document_columns(status_enum: sa.Enum) -> list[sa.Column]:
    return [
        sa.Column('knowledge_base_id', sa.Uuid(), nullable=False),
        sa.Column('filename', sa.String(length=500), nullable=False),
        sa.Column('content_type', sa.String(length=200), nullable=False),
        sa.Column('size_bytes', sa.BigInteger(), nullable=False),
        sa.Column('sha256', sa.String(length=64), nullable=False),
        sa.Column('storage_path', sa.String(length=1000), nullable=False),
        sa.Column('status', status_enum, nullable=False),
        sa.Column('error_message', sa.Text(), nullable=True),
        sa.Column('id', sa.Uuid(), nullable=False),
        sa.Column('created_at', sa.DateTime(timezone=True), nullable=False),
        sa.Column('updated_at', sa.DateTime(timezone=True), nullable=False),
    ]


_DOCUMENT_TABLE_ARGS = (
    sa.ForeignKeyConstraint(
        ['knowledge_base_id'], ['knowledge_bases.id'],
        name='fk_documents_knowledge_base_id_knowledge_bases', ondelete='CASCADE',
    ),
    sa.PrimaryKeyConstraint('id', name='pk_documents'),
    sa.UniqueConstraint('knowledge_base_id', 'sha256', name='uq_documents_knowledge_base_id'),
)

_SELECT_COLUMNS = (
    'knowledge_base_id, filename, content_type, size_bytes, sha256, storage_path, '
    'status, error_message, id, created_at, updated_at'
)


def _status_case(status_map: dict[str, str]) -> str:
    """SQL CASE expression translating old status values as rows are copied."""
    branches = ' '.join(
        f"WHEN '{old}' THEN '{new}'" for old, new in status_map.items()
    )
    return f'CASE status {branches} ELSE status END'


def _rebuild(status_enum: sa.Enum, status_map: dict[str, str]) -> None:
    """Rebuild ``documents`` with the given status enum, remapping rows."""
    op.create_table(
        'documents_new',
        *_document_columns(status_enum),
        *_DOCUMENT_TABLE_ARGS,
    )
    select_columns = _SELECT_COLUMNS.replace('status,', f'{_status_case(status_map)},', 1)
    op.execute(
        f'INSERT INTO documents_new ({_SELECT_COLUMNS}) SELECT {select_columns} FROM documents'
    )
    op.drop_table('documents')
    op.rename_table('documents_new', 'documents')
    op.create_index(
        'ix_documents_knowledge_base_id_status', 'documents',
        ['knowledge_base_id', 'status'], unique=False,
    )


def upgrade() -> None:
    _rebuild(_NEW_ENUM, _UPGRADE_STATUS_MAP)


def downgrade() -> None:
    _rebuild(_OLD_ENUM, _DOWNGRADE_STATUS_MAP)
