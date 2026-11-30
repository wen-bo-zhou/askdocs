"""Shared repository behaviour.

Repositories flush but never commit — the transaction boundary belongs to the
caller (``Database.session_scope`` or a FastAPI dependency), so several
repository calls can participate in one atomic unit of work.
"""

import uuid

from sqlalchemy import select
from sqlalchemy.orm import Session

from askdocs.models import Base


class Repository[ModelT: Base]:
    model: type[ModelT]

    def __init__(self, session: Session) -> None:
        self.session = session

    def get(self, entity_id: uuid.UUID) -> ModelT | None:
        return self.session.get(self.model, entity_id)

    def add(self, entity: ModelT) -> ModelT:
        self.session.add(entity)
        self.session.flush()
        return entity

    def delete(self, entity: ModelT) -> None:
        self.session.delete(entity)
        self.session.flush()

    def list_all(self, *, limit: int = 100, offset: int = 0) -> list[ModelT]:
        stmt = select(self.model).limit(limit).offset(offset)
        return list(self.session.scalars(stmt))
