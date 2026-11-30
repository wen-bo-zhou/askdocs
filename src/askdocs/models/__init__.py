"""SQLAlchemy models for AskDocs.

Importing this package registers every table on ``Base.metadata``, which both
``Database.create_all()`` and Alembic autogenerate rely on.
"""

from askdocs.models.base import Base, TimestampMixin, utcnow
from askdocs.models.chat import Conversation, Message, MessageRole, QueryTrace
from askdocs.models.identity import Membership, MembershipRole, User, Workspace
from askdocs.models.jobs import Job, JobStatus
from askdocs.models.knowledge import (
    Chunk,
    Document,
    DocumentStatus,
    InvalidDocumentTransition,
    KnowledgeBase,
    can_transition,
    validate_transition,
)

__all__ = [
    "Base",
    "Chunk",
    "Conversation",
    "Document",
    "DocumentStatus",
    "InvalidDocumentTransition",
    "Job",
    "JobStatus",
    "KnowledgeBase",
    "Membership",
    "MembershipRole",
    "Message",
    "MessageRole",
    "QueryTrace",
    "TimestampMixin",
    "User",
    "Workspace",
    "can_transition",
    "utcnow",
    "validate_transition",
]
