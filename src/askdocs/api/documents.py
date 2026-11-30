"""Document endpoints: multipart upload, listing, detail, delete, retry.

Uploads are validated (extension whitelist, size ceiling), deduplicated by
sha256 per knowledge base, stored under the configured storage root at a
content-addressed path, and registered with status ``uploaded``. The
``uploaded → processing → ready/failed → retrying`` lifecycle itself is
enforced in the repository, so no endpoint (and no future worker) can skip
states. Deleting a document removes both the database row — chunks cascade —
and the stored file.

Permission model mirrors knowledge bases: members can read, admins upload,
delete, and retry. Non-members get the same 404 as a missing id, including
for a document id that exists under another knowledge base.
"""

import hashlib
import logging
import uuid
from pathlib import Path
from typing import Annotated

from fastapi import (
    APIRouter,
    Depends,
    HTTPException,
    Query,
    Request,
    Response,
    UploadFile,
    status,
)
from sqlalchemy.exc import IntegrityError

from askdocs.api.deps import (
    KnowledgeBaseContext,
    SessionDep,
    require_knowledge_base_role,
)
from askdocs.api.schemas import DocumentResponse
from askdocs.audit import audit_event
from askdocs.ingestion import enqueue_ingest_job
from askdocs.models import Document, DocumentStatus, MembershipRole
from askdocs.repositories.jobs import JobRepository
from askdocs.repositories.knowledge import DocumentRepository
from askdocs.storage import LocalFileStorage

logger = logging.getLogger(__name__)

router = APIRouter(tags=["documents"])

# Extensions S06 knows how to parse. Anything else is rejected before a single
# byte is persisted.
ALLOWED_EXTENSIONS = frozenset({".md", ".pdf", ".docx"})

_READ_CHUNK = 64 * 1024

_NOT_FOUND = HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Not found")

MemberKnowledgeBaseDep = Annotated[
    KnowledgeBaseContext, Depends(require_knowledge_base_role())
]
AdminKnowledgeBaseDep = Annotated[
    KnowledgeBaseContext, Depends(require_knowledge_base_role(MembershipRole.ADMIN))
]


class _UploadTooLarge(Exception):
    pass


def _read_upload(file: UploadFile, max_bytes: int) -> bytes:
    """Read the upload, failing as soon as the ceiling is exceeded."""
    chunks: list[bytes] = []
    total = 0
    while chunk := file.file.read(_READ_CHUNK):
        total += len(chunk)
        if total > max_bytes:
            raise _UploadTooLarge
        chunks.append(chunk)
    return b"".join(chunks)


def _get_document_or_404(
    repo: DocumentRepository, knowledge_base_id: uuid.UUID, document_id: uuid.UUID
) -> Document:
    document = repo.get_for_knowledge_base(knowledge_base_id, document_id)
    if document is None:
        raise _NOT_FOUND
    return document


@router.post(
    "/knowledge-bases/{knowledge_base_id}/documents",
    response_model=DocumentResponse,
    status_code=status.HTTP_201_CREATED,
)
def upload_document(
    context: AdminKnowledgeBaseDep,
    session: SessionDep,
    request: Request,
    response: Response,
    file: UploadFile,
) -> DocumentResponse:
    settings = request.app.state.settings
    storage: LocalFileStorage = request.app.state.storage

    filename = file.filename or ""
    extension = Path(filename).suffix.lower()
    if extension not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
            detail=f"Unsupported file type '{extension or filename}'; allowed: .md, .pdf, .docx",
        )
    try:
        data = _read_upload(file, settings.max_upload_bytes)
    except _UploadTooLarge:
        raise HTTPException(
            status_code=status.HTTP_413_CONTENT_TOO_LARGE,
            detail=f"File exceeds the {settings.max_upload_bytes}-byte upload limit",
        ) from None
    if not data:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Empty file")

    sha256 = hashlib.sha256(data).hexdigest()
    knowledge_base = context.knowledge_base
    documents = DocumentRepository(session)

    existing = documents.get_by_hash(knowledge_base_id=knowledge_base.id, sha256=sha256)
    if existing is None and (
        documents.count_for_knowledge_base(knowledge_base.id) >= settings.max_documents_per_kb
    ):
        # Quota check only applies to genuinely new documents — re-uploading
        # bytes the KB already holds is a dedup hit, not growth.
        request.app.state.metrics.increment("askdocs_uploads_rejected_total", reason="quota")
        audit_event(
            "document.upload",
            outcome="failure",
            reason="quota_exceeded",
            actor_id=str(context.user.id),
            knowledge_base_id=str(knowledge_base.id),
            document_filename=filename,
        )
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=(
                f"Knowledge base already holds the maximum of "
                f"{settings.max_documents_per_kb} documents"
            ),
        )
    created = False
    if existing is None:
        relative_path = f"{knowledge_base.id}/{sha256}{extension}"
        storage.save(relative_path, data)
        try:
            document = documents.create(
                knowledge_base=knowledge_base,
                filename=filename,
                content_type=file.content_type or "application/octet-stream",
                size_bytes=len(data),
                sha256=sha256,
                storage_path=relative_path,
            )
            created = True
        except IntegrityError:
            # Lost a dedup race against a concurrent upload of the same bytes:
            # the unique (knowledge_base_id, sha256) constraint already created
            # the row. The stored file is content-addressed, so the winner's
            # copy is byte-identical — just return the existing document.
            session.rollback()
            document = documents.get_by_hash(
                knowledge_base_id=knowledge_base.id, sha256=sha256
            )
            if document is None:  # pragma: no cover - defensive
                raise
    else:
        document = existing

    if created:
        # Same transaction as the document row: an upload can never exist
        # without its ingest job, nor the reverse. Re-uploads (dedup hits)
        # reuse the job the first upload created — no duplicate work.
        enqueue_ingest_job(JobRepository(session), document)

    audit_event(
        "document.upload",
        actor_id=str(context.user.id),
        knowledge_base_id=str(knowledge_base.id),
        document_id=str(document.id),
        document_filename=filename,
        size_bytes=len(data),
        deduplicated=existing is not None,
    )

    # A pre-existing row means this upload was a duplicate: report success
    # without pretending a second document was created.
    if existing is not None:
        response.status_code = status.HTTP_200_OK
    return DocumentResponse.model_validate(document)


@router.get(
    "/knowledge-bases/{knowledge_base_id}/documents", response_model=list[DocumentResponse]
)
def list_documents(
    context: MemberKnowledgeBaseDep,
    session: SessionDep,
    status_filter: Annotated[
        DocumentStatus | None, Query(alias="status", description="Filter by document status")
    ] = None,
) -> list[DocumentResponse]:
    documents = DocumentRepository(session).list_for_knowledge_base(
        context.knowledge_base.id, status=status_filter
    )
    return [DocumentResponse.model_validate(document) for document in documents]


@router.get(
    "/knowledge-bases/{knowledge_base_id}/documents/{document_id}",
    response_model=DocumentResponse,
)
def read_document(
    context: MemberKnowledgeBaseDep, session: SessionDep, document_id: uuid.UUID
) -> DocumentResponse:
    document = _get_document_or_404(
        DocumentRepository(session), context.knowledge_base.id, document_id
    )
    return DocumentResponse.model_validate(document)


@router.delete(
    "/knowledge-bases/{knowledge_base_id}/documents/{document_id}",
    status_code=status.HTTP_204_NO_CONTENT,
)
def delete_document(
    context: AdminKnowledgeBaseDep,
    session: SessionDep,
    request: Request,
    document_id: uuid.UUID,
) -> Response:
    documents = DocumentRepository(session)
    document = _get_document_or_404(documents, context.knowledge_base.id, document_id)
    storage: LocalFileStorage = request.app.state.storage
    # Delete the row first (chunks cascade with it); file removal is
    # best-effort but must not silently fail either — a stale object with no
    # database owner is exactly the leak this endpoint exists to prevent.
    documents.delete(document)
    try:
        storage.delete(document.storage_path)
    except OSError:
        logger.warning(
            "failed to delete stored file for document",
            extra={"document_id": str(document.id), "storage_path": document.storage_path},
        )
    audit_event(
        "document.delete",
        actor_id=str(context.user.id),
        knowledge_base_id=str(context.knowledge_base.id),
        document_id=str(document_id),
        document_filename=document.filename,
    )
    return Response(status_code=status.HTTP_204_NO_CONTENT)


@router.post(
    "/knowledge-bases/{knowledge_base_id}/documents/{document_id}/retry",
    response_model=DocumentResponse,
)
def retry_document(
    context: AdminKnowledgeBaseDep, session: SessionDep, document_id: uuid.UUID
) -> DocumentResponse:
    documents = DocumentRepository(session)
    document = _get_document_or_404(documents, context.knowledge_base.id, document_id)
    if document.status != DocumentStatus.FAILED:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=f"Only failed documents can be retried (status: {document.status})",
        )
    # FAILED → RETRYING is validated inside the repository; requeueing the
    # document's ingest job in the same transaction hands it back to the
    # worker, which claims RETRYING → PROCESSING.
    documents.update_status(document, DocumentStatus.RETRYING)
    enqueue_ingest_job(JobRepository(session), document)
    audit_event(
        "document.retry",
        actor_id=str(context.user.id),
        knowledge_base_id=str(context.knowledge_base.id),
        document_id=str(document.id),
    )
    return DocumentResponse.model_validate(document)
