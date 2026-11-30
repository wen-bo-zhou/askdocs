# AskDocs

Enterprise knowledge-base Q&A: document ingestion, permission-safe hybrid retrieval,
cited streaming answers, evaluation metrics, and observability.

## Development

Managed with [uv](https://docs.astral.sh/uv/). Python is provided by uv; no global
install is required.

```bash
uv sync                 # install dependencies into .venv
uv run ruff check .     # lint
uv run pytest           # tests
uv run uvicorn askdocs.main:app --reload   # run the API locally
```

Health endpoints: `GET /healthz` (liveness) and `GET /readyz` (readiness, includes a
database check).

## Persistence

SQLAlchemy 2.x models live in `src/askdocs/models/` (users, workspaces, memberships,
knowledge bases, documents, chunks, conversations, messages, jobs, query traces).
All database access goes through the repository layer in `src/askdocs/repositories/`;
repositories flush, and the caller owns the transaction via `Database.session_scope()`.

The database URL comes from `ASKDOCS_DATABASE_URL` (default `sqlite:///./askdocs.db`;
use a PostgreSQL URL in production).

```bash
uv run alembic upgrade head    # apply migrations
uv run alembic revision --autogenerate -m "describe change"   # after model changes
uv run alembic check           # verify models and migrations are in sync
```

Tests and throwaway databases can skip migrations via `Database.create_all()`.

## Background jobs

Long-running work (document ingestion today) runs on a database-backed queue —
no Redis required locally, with the same `jobs` table kept as the idempotency
and audit record under a production Celery/Redis deployment. Enqueueing is
idempotent by `idempotency_key` (one job per logical task, e.g.
`ingest_document:{document_id}`); the worker claims jobs with
`FOR UPDATE SKIP LOCKED` on PostgreSQL, stamps `locked_by`/`locked_at`, and
reclaims jobs whose lock went stale (worker crash). Failures retry with
exponential backoff (`ASKDOCS_JOB_BACKOFF_BASE_SECONDS` × 2^(attempt−1), capped
by `ASKDOCS_JOB_BACKOFF_MAX_SECONDS`) until `max_attempts`, then dead-letter as
`failed`; unrecoverable errors (`PermanentJobError`) dead-letter immediately.

```bash
uv run python -m askdocs.worker          # poll for jobs (Ctrl-C to stop)
uv run python -m askdocs.worker --once   # drain runnable jobs, then exit
```

Uploading a document (`POST /api/v1/knowledge-bases/{id}/documents`) enqueues
its ingest job in the same transaction; retrying a failed document
(`POST .../documents/{id}/retry`) requeues that same job.

## Parsing & chunking

The ingest handler drives a document `uploaded → processing → ready` (or
`failed`). Parsers for Markdown, PDF, and DOCX (`src/askdocs/parsing.py`)
turn stored bytes into ordered blocks that keep the heading hierarchy
(`heading_path`) and, for PDFs, the 1-based page number. Chunks
(`src/askdocs/chunking.py`) never cross a heading boundary; within a section,
paragraphs pack up to `ASKDOCS_CHUNK_SIZE` characters (default 1200) and
consecutive chunks share `ASKDOCS_CHUNK_OVERLAP` characters of context
(default 200); oversized paragraphs split with a sliding window. Each stored
chunk carries `format`, `heading_path`, `heading`, `page_start`/`page_end`,
and `char_count` metadata plus an estimated `token_count`. Unparseable files
(corrupt, encrypted, scanned-without-text, or empty) fail as permanent job
errors with a user-facing `error_message` on the document — no retries are
burned, and the retry endpoint gives a fixed file a fresh run.

## Embeddings & the vector index

Model access goes through provider interfaces (`src/askdocs/providers.py`):
`EmbeddingProvider`, `RerankerProvider`, and `LLMProvider`. Local dev and CI
run deterministic fakes — the fake embedder hashes each word token into a
signed vector bucket, so same text always gives the same unit vector, texts
sharing words are genuinely similar, and disjoint texts are orthogonal. No
network or API keys needed. Production registers HTTP-backed adapters behind
the same interfaces via `build_embedding_provider` (configured with
`ASKDOCS_EMBEDDING_PROVIDER` / `ASKDOCS_EMBEDDING_DIMENSION`).

After chunking, the ingest handler embeds every chunk and writes the vectors
through the `VectorIndex` interface (`src/askdocs/indexing.py`). Locally each
chunk row carries its embedding as a JSON column (`embedding`, plus
`embedding_model` so a model swap can find stale rows) and search scores
cosine similarity in Python. A production adapter backs the same interface
with pgvector or Elasticsearch/OpenSearch kNN without touching the write
path; every search is filtered by `knowledge_base_id` in the store, which is
what keeps retrieval permission-safe. An embedding failure marks the document
`failed` with a user-facing message and dead-letters the job, exactly like a
parse failure — the retry endpoint re-embeds once the provider is fixed.

## Retrieval

`POST /api/v1/knowledge-bases/{id}/search` runs permission-safe hybrid
retrieval (`src/askdocs/retrieval.py`): SQLite FTS5/BM25 over the
`chunks_fts` virtual table (kept in sync with `chunks` by triggers; the
`FullTextIndex` interface is where Elasticsearch/OpenSearch plugs in) plus
cosine vector search, merged with Reciprocal Rank Fusion (k=60) and
re-scored by the configured reranker. Both retrievers filter by
knowledge-base id *in the store* — an inaccessible knowledge base's chunks
never enter the candidate list — and only `ready` documents are searchable.
Each candidate carries full citation metadata (document, chunk ordinal,
heading path, page span, per-stage scores), and every search persists a
`query_traces` row with per-stage diagnostics.

## Chat & streaming answers

Conversations live under a knowledge base: `POST
/api/v1/knowledge-bases/{id}/conversations` to start one, `GET
/api/v1/conversations/{id}` for the transcript. `POST
/api/v1/conversations/{id}/messages` asks a question and streams the answer
as Server-Sent Events (`src/askdocs/chat.py`): `meta` (ids + rewritten
query) → `retrieval` (numbered evidence candidates) → `delta` (answer text
as generated) → `completed` (persisted message, citations, refusal flag);
a provider failure ends the stream with `error` instead.

The question is first rewritten by a deterministic rule-based rewriter
(anaphoric follow-ups like "and where do I do it?" get the previous user
question prepended; the `QueryRewriter` interface is where an LLM rewriter
plugs in). Retrieval then runs over exactly the conversation's knowledge
base. If there are no candidates or the best candidate's score is below
`ASKDOCS_CHAT_MIN_EVIDENCE_SCORE`, the assistant refuses explicitly — the
LLM is never called — and the refusal streams and persists like any answer.
Otherwise the evidence is numbered 1..N in the prompt, and `[n]` markers in
the generated answer resolve against exactly that numbering; out-of-range
markers are dropped, so a persisted citation always points at a real
candidate. The user message commits before streaming starts (a disconnect
never loses the question); the assistant message, its citations, and the
query trace commit after the last delta. `LLMProvider.stream` defaults to
lossless re-chunking of `generate`, so every provider streams; the local
fake (`ASKDOCS_LLM_PROVIDER=fake`) is deterministic and scriptable.

Conversations are private to their creator: anyone else — including
workspace members — gets the same 404 as a missing id, and losing workspace
membership kills access to one's own conversations too.

## Evaluation

The evaluation harness (`src/askdocs/evaluation/`) measures retrieval and
answer quality against a JSONL dataset: a corpus file (one markdown document
per line: `knowledge_base`, `filename`, `content`) and a cases file (one
question per line: `id`, `question`, the accessible `knowledge_base`,
`answerable`, and for answerable questions the `expected` documents, each
optionally pinned to a section with `chunk_contains`). Asking a covered
question against a knowledge base that does not cover it makes an
unanswerable case — that is how permission scoping is evaluated.

```
uv run python -m askdocs.evaluation
```

runs the built-in sample dataset (5 documents, 9 cases) and writes
`reports/evaluation/evaluation-report.json` and `.md`; `--dataset` /
`--corpus` point at a custom pair, `--configs` selects among `pure-vector`,
`hybrid`, and `hybrid+rerank`. Every case runs end-to-end on a scratch
database through the real ingestion pipeline and the production retrieval,
refusal-gate, and citation-extraction code. The report compares the
configurations on Recall@5 and MRR@10 (answerable cases), refusal accuracy
(all cases), and citation hit rate (answered answerable cases), plus false
refusals and missed refusals. The sample corpus covers its questions
cleanly, so a healthy pipeline saturates every metric — any drop is a
regression signal; larger custom corpora discriminate between the configs.

## Authentication & permissions

All API routes are mounted under `/api/v1`. Passwords are hashed with
PBKDF2-HMAC-SHA256 (600k iterations, self-describing storage format); sessions are
HS256 JWTs signed with `ASKDOCS_SECRET_KEY` (a built-in dev default is used locally —
production refuses to start without a real secret of 32+ characters).

Endpoints: `POST /api/v1/auth/register`, `POST /api/v1/auth/login`,
`GET /api/v1/auth/me`, workspace CRUD under `/api/v1/workspaces`, and knowledge bases
under `/api/v1/workspaces/{id}/knowledge-bases` plus `GET /api/v1/knowledge-bases/{id}`.

Authorization is enforced by FastAPI dependencies (`src/askdocs/api/deps.py`) that run
*before* any endpoint query: `get_current_user` validates the bearer token (401
otherwise), `require_workspace_role` / `require_knowledge_base_role` resolve the
caller's membership and role (`owner` > `admin` > `member`). Callers with no membership
get a 404 indistinguishable from a nonexistent id (no existence leak); members lacking
the required role get 403.

## Observability & hardening

Every response carries `X-Request-ID`/`X-Trace-ID` (client-supplied ids are honoured
when they match a safe alphabet, replaced otherwise). The ids are context variables
(`src/askdocs/observability.py`), so every log record emitted inside a request — API,
retrieval, model calls — carries them via `RequestContextFilter`; the ingest-job
payload snapshots the trace id, and the worker re-binds it, so a document's logs join
the upload request's trace. The access log line (`request completed`) records method,
path, status, and duration for every request.

`GET /metrics` exposes Prometheus text format from an in-process registry: HTTP request
counters and latency histograms (UUID path segments collapsed to `{id}` to bound label
cardinality), retrieval latency, LLM prompt/completion token usage (estimated until a
provider reports real usage), job failures by type, rate-limit rejections, and quota
rejections. The worker records into the same registry interface, so a Prometheus push
gateway can replace the scrape in production.

Sensitive data never reaches the log stream: `SensitiveDataFilter` replaces extras whose
key names a credential (password, token, authorization, api key, …) with `***` and masks
bearer tokens inside free text, at the handler boundary so every sink is covered.
Security-relevant actions emit structured audit events on the `askdocs.audit` logger
(`event_type="audit"`, stable `action` names like `auth.login` / `document.upload`,
`outcome`, actor and resource ids) that join back to the request via `request_id`.

Hardening: fixed-window rate limiting keyed by client address — a strict bucket for
`auth/login`+`auth/register` (default 10/min, credential-stuffing brake) and a general
API bucket (default 120/min); 429 responses carry `Retry-After`, and `/healthz`,
`/readyz`, `/metrics` are exempt so probes keep working. The in-process limiter sits
behind an interface a Redis implementation can replace for multi-process deployments.
Uploads are bounded three ways: extension whitelist (415), size ceiling (413), and a
per-knowledge-base document quota (409, dedup hits exempt). Every response carries
security headers (`X-Content-Type-Options`, `X-Frame-Options`, `Referrer-Policy`,
restrictive CSP; HSTS in production only). All knobs are `ASKDOCS_`-prefixed settings:
`rate_limit_enabled`, `rate_limit_requests`, `auth_rate_limit_requests`,
`rate_limit_window_seconds`, `max_documents_per_kb`.

In production, block `/metrics` at the ingress and scrape it from the internal network;
route `event_type="audit"` records to a tamper-evident sink.

## Deployment

Everything above runs locally with zero services (SQLite + in-process worker +
fake providers). The production shape lives in `Dockerfile` and
`docker-compose.yml`:

```bash
cp .env.example .env          # set ASKDOCS_SECRET_KEY (32+ chars) at minimum
docker compose build
docker compose run --rm migrate   # alembic upgrade head
docker compose run --rm seed      # demo user/workspace/KB + ingested docs
docker compose up                 # api on :8000, worker polling
```

The image is a two-stage uv build: dependencies resolve from `uv.lock` with
the `postgres` extra (psycopg driver), and the runtime stage is a slim
`python:3.12-slim` with no build tools. The API and worker share the image —
the worker service just overrides the command. Migrations run as a one-off
`migrate` service so N API replicas never race them; uploads live on a shared
`storage` volume mounted at `ASKDOCS_STORAGE_DIR` in both services.

Adapter status, honestly: the relational store is plain SQLAlchemy, so
`ASKDOCS_DATABASE_URL=postgresql+psycopg://…` works against the bundled
PostgreSQL (the FTS migration and triggers are SQLite-only and skip other
dialects cleanly). Full-text search on Postgres, however, expects
Elasticsearch/OpenSearch behind the `FullTextIndex` interface — that adapter
is **not implemented yet**; the `elasticsearch` service is provisioned so the
seam has somewhere to point. Redis is provisioned for the rate-limiter and
Celery seams, which likewise default to the in-process implementations.
`/metrics` is unauthenticated by design: block it at the ingress and scrape
internally. HSTS and the production secret-key check activate with
`ASKDOCS_ENVIRONMENT=production`.

Local smoke without Docker:

```bash
uv run python -m scripts.seed       # demo data against ASKDOCS_DATABASE_URL
uv run python -m scripts.smoke_e2e  # register→upload→ingest→search→SSE chat→eval
```

## Layout

- `src/askdocs/config.py` — environment-driven settings (pydantic-settings)
- `src/askdocs/logging.py` — structured JSON logging setup, redaction + request-context filters
- `src/askdocs/observability.py` — request/trace context, metrics registry, rate limiter, ASGI middleware
- `src/askdocs/audit.py` — structured audit events (`askdocs.audit` logger)
- `src/askdocs/main.py` — FastAPI app factory, health routes, `/metrics`
- `src/askdocs/security.py` — password hashing and JWT issue/verify
- `src/askdocs/api/` — routers, request/response schemas, auth/permission dependencies
- `src/askdocs/db.py` — engine/session management (SQLite pragmas, session scope)
- `src/askdocs/models/` — SQLAlchemy models and enums
- `src/askdocs/repositories/` — repository layer
- `src/askdocs/storage.py` — content-addressed local file storage for uploads
- `src/askdocs/parsing.py` — Markdown/PDF/DOCX parsers → structured blocks
- `src/askdocs/chunking.py` — structure-aware chunking with size/overlap config
- `src/askdocs/worker.py` — job worker: claim/execute, backoff, CLI (`python -m askdocs.worker`)
- `src/askdocs/ingestion.py` — ingest-job enqueue helpers, worker handler, handler registry
- `src/askdocs/providers.py` — embedding/rerank/LLM provider interfaces + deterministic fakes
- `src/askdocs/indexing.py` — vector index interface, SQLite cosine implementation
- `src/askdocs/retrieval.py` — hybrid retrieval: FTS5/BM25 + vector, RRF fusion, rerank
- `src/askdocs/chat.py` — chat orchestration: query rewrite, evidence gate, citations, SSE events
- `migrations/` — Alembic environment and revisions
- `tests/` — pytest suite
- `AUTOMATION.md` — automation runbook and step state
