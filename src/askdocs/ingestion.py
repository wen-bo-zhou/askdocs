"""Document ingestion glue: enqueue helpers and the worker-side handler.

Upload (S04) registers a document; this module turns that into work. Every
document has exactly one ingest job, keyed ``ingest_document:{document_id}``,
so re-uploads and double-clicks cannot create duplicate work — and because
the handler runs inside the worker's transaction with the job's state, a
claimed document, its chunks, and the job can never disagree after a crash.

The handler (S06) drives the full pipeline: claim the document
(UPLOADED/RETRYING → PROCESSING), read the stored bytes, parse them into
structured blocks, chunk the blocks, persist the chunks, and mark the
document READY. Parse failures (corrupt/encrypted/scanned/empty files) are
permanent: the document goes to FAILED with a user-facing
``error_message`` and the job dead-letters without burning retries.

S07 extends the tail of the pipeline: every chunk is embedded with the
configured ``EmbeddingProvider`` and the vectors are written through the
``VectorIndex`` in the same transaction, so a READY document always has its
chunks queryable. Embedding failures mark the document FAILED (like parse
failures) and dead-letter the job — the retry endpoint restarts ingestion
once the provider issue is fixed.
"""

import uuid
from typing import Any

from sqlalchemy.orm import Session

from askdocs.chunking import ChunkingConfig, chunk_document
from askdocs.config import get_settings
from askdocs.indexing import SQLiteVectorIndex, VectorIndex
from askdocs.models import Document, DocumentStatus, Job, JobStatus
from askdocs.observability import current_trace_id
from askdocs.parsing import DocumentParseError, parse_document
from askdocs.providers import EmbeddingProvider, ProviderError, build_embedding_provider
from askdocs.repositories.jobs import JobRepository
from askdocs.repositories.knowledge import ChunkRepository, DocumentRepository
from askdocs.storage import LocalFileStorage
from askdocs.worker import JobHandler, PermanentJobError

INGEST_JOB_TYPE = "ingest_document"


def ingest_idempotency_key(document_id: uuid.UUID) -> str:
    return f"{INGEST_JOB_TYPE}:{document_id}"


def enqueue_ingest_job(jobs: JobRepository, document: Document) -> Job:
    """Idempotently enqueue ingestion for a document.

    The first call creates the job; later calls return the existing one. A
    terminal job (a previous ingestion that succeeded or dead-lettered) is
    requeued with a fresh attempt budget — that is how the retry endpoint
    restarts ingestion without ever holding two jobs for one document.
    """
    job = jobs.enqueue(
        type=INGEST_JOB_TYPE,
        idempotency_key=ingest_idempotency_key(document.id),
        payload={"document_id": str(document.id), "trace_id": current_trace_id()},
    )
    if job.status in (JobStatus.SUCCEEDED, JobStatus.FAILED):
        job = jobs.requeue(job)
    return job


def _read_document_bytes(document: Document, storage: LocalFileStorage) -> bytes:
    try:
        path = storage.absolute_path(document.storage_path)
    except ValueError as exc:
        raise PermanentJobError(
            f"document {document.id} has an invalid storage path: {exc}"
        ) from exc
    try:
        return path.read_bytes()
    except FileNotFoundError:
        raise PermanentJobError(
            f"stored file for document {document.id} is missing: {document.storage_path}"
        ) from None
    except OSError as exc:
        raise PermanentJobError(
            f"stored file for document {document.id} is unreadable: {exc}"
        ) from exc


def handle_ingest_document(
    session: Session,
    job: Job,
    *,
    storage: LocalFileStorage | None = None,
    chunking_config: ChunkingConfig | None = None,
    embedding_provider: EmbeddingProvider | None = None,
    vector_index: VectorIndex | None = None,
) -> dict[str, Any]:
    """Run one document through the parse/chunk/embed pipeline.

    Delivery is at-least-once, so the handler must tolerate seeing a document
    that was already fully ingested: READY short-circuits to success with no
    repeated side effect, and re-running the pipeline for a PROCESSING
    document is safe because ``ChunkRepository.replace_for_document`` swaps
    chunks atomically before vectors are re-written. Unrecoverable situations
    (malformed payload, deleted document, unparseable file, rejected
    embedding input) raise ``PermanentJobError`` and dead-letter the job
    instead of burning retries; parse/embed failures additionally record a
    user-facing ``error_message`` on the document before failing.
    """
    try:
        document_id = uuid.UUID(str(job.payload.get("document_id")))
    except (TypeError, ValueError):
        raise PermanentJobError(
            f"invalid ingest payload, expected a document_id UUID: {job.payload!r}"
        ) from None

    document = session.get(Document, document_id)
    if document is None:
        raise PermanentJobError(f"document {document_id} no longer exists")

    documents = DocumentRepository(session)
    if document.status == DocumentStatus.FAILED:
        raise PermanentJobError(
            f"document {document_id} is failed; requeue it via the retry endpoint"
        )
    if document.status == DocumentStatus.READY:
        # Duplicate delivery of a fully ingested document.
        return _result(document, chunk_count=len(document.chunks))
    if document.status in (DocumentStatus.UPLOADED, DocumentStatus.RETRYING):
        documents.update_status(document, DocumentStatus.PROCESSING)
    # PROCESSING: claimed by us (or a crashed attempt we are resuming).

    if storage is None:
        storage = LocalFileStorage(get_settings().storage_dir)
    if embedding_provider is None:
        embedding_provider = build_embedding_provider(get_settings())
    if vector_index is None:
        vector_index = SQLiteVectorIndex(session)
    config = chunking_config or ChunkingConfig(
        chunk_size=get_settings().chunk_size,
        overlap=get_settings().chunk_overlap,
    )

    data = _read_document_bytes(document, storage)
    try:
        parsed = parse_document(data, document.filename)
        chunks = chunk_document(parsed, config)
    except DocumentParseError as exc:
        documents.update_status(document, DocumentStatus.FAILED, error_message=str(exc))
        raise PermanentJobError(
            f"document {document_id} failed to parse: {exc}"
        ) from exc

    chunk_rows = ChunkRepository(session).replace_for_document(document, chunks)
    try:
        vectors = embedding_provider.embed([chunk.text for chunk in chunks])
        vector_index.upsert_for_document(document, vectors, model=embedding_provider.model)
    except ProviderError as exc:
        documents.update_status(
            document, DocumentStatus.FAILED, error_message=f"embedding failed: {exc}"
        )
        raise PermanentJobError(
            f"document {document_id} could not be embedded: {exc}"
        ) from exc
    except ValueError as exc:
        # A provider rejected the input (e.g. empty text) or the vector
        # count did not match the chunk count — re-running unmodified will
        # fail identically, so this is permanent too.
        documents.update_status(
            document, DocumentStatus.FAILED, error_message=f"embedding failed: {exc}"
        )
        raise PermanentJobError(
            f"document {document_id} could not be embedded: {exc}"
        ) from exc

    documents.update_status(document, DocumentStatus.READY)
    return _result(document, chunk_count=len(chunk_rows))


def _result(document: Document, *, chunk_count: int) -> dict[str, Any]:
    return {
        "document_id": str(document.id),
        "status": document.status.value,
        "chunk_count": chunk_count,
    }


def default_handlers(
    *,
    storage: LocalFileStorage | None = None,
    chunking_config: ChunkingConfig | None = None,
    embedding_provider: EmbeddingProvider | None = None,
) -> dict[str, JobHandler]:
    """The handler registry the production worker runs with."""

    def ingest(session: Session, job: Job) -> dict[str, Any]:
        return handle_ingest_document(
            session,
            job,
            storage=storage,
            chunking_config=chunking_config,
            embedding_provider=embedding_provider,
        )

    return {INGEST_JOB_TYPE: ingest}
