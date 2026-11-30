"""Load demo data and ingest it, so a fresh deployment is immediately usable.

Creates a demo user, workspace, knowledge base, and three markdown documents,
then drains the job queue so the documents reach ``ready`` and are searchable.
Idempotent: existing users/workspaces/documents are reused, so re-running is a
no-op beyond re-checking state.

    uv run python -m scripts.seed

Inside docker-compose: ``docker compose run --rm seed``.
"""

import hashlib
import logging
from datetime import timedelta

from alembic import command
from alembic.config import Config

from askdocs.chunking import ChunkingConfig
from askdocs.config import get_settings
from askdocs.db import Database
from askdocs.ingestion import default_handlers, enqueue_ingest_job
from askdocs.logging import configure_logging
from askdocs.models import DocumentStatus, MembershipRole
from askdocs.providers import build_embedding_provider
from askdocs.repositories.identity import UserRepository, WorkspaceRepository
from askdocs.repositories.jobs import JobRepository
from askdocs.repositories.knowledge import DocumentRepository, KnowledgeBaseRepository
from askdocs.security import hash_password
from askdocs.storage import LocalFileStorage
from askdocs.worker import run_worker

logger = logging.getLogger("askdocs.seed")

DEMO_EMAIL = "demo@askdocs.local"
DEMO_PASSWORD = "demo-password-123"  # local demo credential, printed by seed
DEMO_WORKSPACE_SLUG = "demo"
DEMO_KB_NAME = "IT & HR Handbook"

SAMPLE_DOCUMENTS: dict[str, str] = {
    "it-support-guide.md": """# IT Support Guide

## Passwords

To reset your password, open the self-service portal at the intranet home page
and choose "Reset password". You will receive a verification code by email.
Passwords must be at least 12 characters and cannot reuse the last five.

If the portal is unreachable, contact the IT helpdesk at extension 4357.

## VPN Access

The corporate VPN requires the AnyConnect client and a hardware token. New
employees receive the client bundle from IT on their first day. Tokens are
issued in person at the IT office on the third floor.
""",
    "hr-handbook.md": """# HR Handbook

## Vacation Policy

Full-time employees accrue 15 vacation days per year, rising to 20 after five
years of service. Vacation requests go through the HR portal and need manager
approval at least three business days in advance.

## Expenses

Business expenses are reimbursed through the finance portal. Receipts are
required for any single expense above 50 yuan, and reports must be filed
within 30 days of the purchase.
""",
    "product-faq.md": """# Product FAQ

## Supported File Types

The document library accepts Markdown, PDF, and DOCX files up to 20 MB each.
Scanned PDFs without a text layer cannot be indexed and are rejected during
processing.

## Retrieval Quality

Answers cite the exact document section they were drawn from. When the
library does not contain enough evidence, the assistant refuses to answer
instead of guessing.
""",
}


def apply_migrations(database_url: str) -> None:
    """Bring the target database to head first; a no-op when already current."""
    config = Config("alembic.ini")
    config.set_main_option("sqlalchemy.url", database_url)
    command.upgrade(config, "head")


def seed() -> None:
    settings = get_settings()
    configure_logging(settings.log_level, settings.log_json)
    apply_migrations(settings.database_url)
    database = Database(settings.database_url)
    storage = LocalFileStorage(settings.storage_dir)

    with database.session_scope() as session:
        users = UserRepository(session)
        workspaces = WorkspaceRepository(session)
        knowledge_bases = KnowledgeBaseRepository(session)
        documents = DocumentRepository(session)
        jobs = JobRepository(session)

        user = users.get_by_email(DEMO_EMAIL)
        if user is None:
            user = users.create(
                email=DEMO_EMAIL,
                display_name="Demo User",
                password_hash=hash_password(DEMO_PASSWORD),
            )
            logger.info("created demo user %s", DEMO_EMAIL)

        workspace = workspaces.get_by_slug(DEMO_WORKSPACE_SLUG)
        if workspace is None:
            workspace = workspaces.create(
                name="Demo Workspace", slug=DEMO_WORKSPACE_SLUG, owner=user
            )
            logger.info("created workspace %s", DEMO_WORKSPACE_SLUG)
        elif workspaces.get_membership(user_id=user.id, workspace_id=workspace.id) is None:
            workspaces.add_member(workspace, user, role=MembershipRole.OWNER)

        knowledge_base = knowledge_bases.get_by_name(
            workspace_id=workspace.id, name=DEMO_KB_NAME
        )
        if knowledge_base is None:
            knowledge_base = knowledge_bases.create(
                workspace=workspace,
                name=DEMO_KB_NAME,
                description="Sample IT/HR documents loaded by scripts.seed",
            )
            logger.info("created knowledge base %s", DEMO_KB_NAME)

        for filename, content in SAMPLE_DOCUMENTS.items():
            data = content.encode("utf-8")
            sha256 = hashlib.sha256(data).hexdigest()
            if documents.get_by_hash(knowledge_base_id=knowledge_base.id, sha256=sha256):
                continue
            relative_path = f"{knowledge_base.id}/{sha256}.md"
            storage.save(relative_path, data)
            document = documents.create(
                knowledge_base=knowledge_base,
                filename=filename,
                content_type="text/markdown",
                size_bytes=len(data),
                sha256=sha256,
                storage_path=relative_path,
            )
            enqueue_ingest_job(jobs, document)
            logger.info("queued %s for ingestion", filename)

    handlers = default_handlers(
        storage=storage,
        chunking_config=ChunkingConfig(
            chunk_size=settings.chunk_size, overlap=settings.chunk_overlap
        ),
        embedding_provider=build_embedding_provider(settings),
    )
    processed = run_worker(
        database,
        handlers=handlers,
        worker_id="seed",
        poll_interval_seconds=0.1,
        lock_timeout=timedelta(seconds=settings.job_lock_timeout_seconds),
        backoff_base_seconds=settings.job_backoff_base_seconds,
        backoff_max_seconds=settings.job_backoff_max_seconds,
        once=True,
    )

    with database.session_scope() as session:
        ready = len(
            DocumentRepository(session).list_for_knowledge_base(
                knowledge_base.id, status=DocumentStatus.READY
            )
        )
    database.dispose()
    print(
        f"Seed complete: {processed} jobs processed, {ready}/{len(SAMPLE_DOCUMENTS)} "
        f"documents ready.\nLogin: {DEMO_EMAIL} / {DEMO_PASSWORD}"
    )


if __name__ == "__main__":
    seed()
