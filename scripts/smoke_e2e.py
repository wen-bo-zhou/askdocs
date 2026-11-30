"""Final end-to-end smoke: the whole product flow, in-process, no Docker.

Registers a user, creates a workspace + knowledge base, uploads a Markdown
document, drains the ingest worker, runs hybrid search, asks a streaming
question (checking citations), asks an unanswerable question (checking the
refusal), then runs the sample evaluation suite.

    uv run python -m scripts.smoke_e2e

Exits 0 when every stage passes, 1 otherwise; each stage prints PASS/FAIL.
"""

import json
import shutil
import sys
import tempfile
import traceback
from datetime import timedelta
from pathlib import Path

from fastapi.testclient import TestClient

from askdocs.chunking import ChunkingConfig
from askdocs.config import Settings
from askdocs.evaluation.cli import main as evaluation_main
from askdocs.ingestion import default_handlers
from askdocs.main import create_app
from askdocs.models import DocumentStatus
from askdocs.providers import build_embedding_provider
from askdocs.worker import run_worker
from scripts.seed import apply_migrations

DOCUMENT = """# Employee IT Handbook

## Password Reset

To reset your password, open the self-service portal and choose "Reset
password". A verification code arrives by email within two minutes. Passwords
must be at least 12 characters and cannot reuse any of the last five.

## VPN Setup

The corporate VPN requires the AnyConnect client plus a hardware token. New
hires receive the client bundle from IT on day one; tokens are handed out at
the IT office on the third floor.
"""

QUESTION = "How do I reset my password?"
UNANSWERABLE = "quantum banana telescope warranty"


def _check(label: str, condition: bool, detail: str = "") -> bool:
    status = "PASS" if condition else "FAIL"
    suffix = f" — {detail}" if detail else ""
    print(f"[{status}] {label}{suffix}")
    return condition


def _sse_events(body: str) -> list[tuple[str, dict]]:
    events = []
    for block in body.strip().split("\n\n"):
        event = data = None
        for line in block.splitlines():
            if line.startswith("event: "):
                event = line.removeprefix("event: ")
            elif line.startswith("data: "):
                data = json.loads(line.removeprefix("data: "))
        if event and data is not None:
            events.append((event, data))
    return events


def run() -> bool:
    ok = True
    tmp_dir = tempfile.mkdtemp(prefix="askdocs-smoke-")
    app = None
    try:
        tmp_path = Path(tmp_dir)
        settings = Settings(
            environment="test",
            database_url=f"sqlite:///{tmp_path / 'smoke.db'}",
            storage_dir=str(tmp_path / "storage"),
            log_json=False,
        )
        apply_migrations(settings.database_url)
        app = create_app(settings)
        client = TestClient(app)

        # --- auth & tenancy -------------------------------------------------
        response = client.post(
            "/api/v1/auth/register",
            json={
                "email": "smoke@example.com",
                "display_name": "Smoke",
                "password": "smoke-pass-123",
            },
        )
        ok &= _check("register", response.status_code == 201, str(response.status_code))
        response = client.post(
            "/api/v1/auth/login", json={"email": "smoke@example.com", "password": "smoke-pass-123"}
        )
        token = response.json().get("access_token", "")
        ok &= _check("login returns token", response.status_code == 200 and bool(token))
        headers = {"Authorization": f"Bearer {token}"}

        response = client.post(
            "/api/v1/workspaces", json={"name": "Smoke WS", "slug": "smoke"}, headers=headers
        )
        workspace_id = response.json().get("id", "")
        ok &= _check("create workspace", response.status_code == 201, str(response.status_code))
        response = client.post(
            f"/api/v1/workspaces/{workspace_id}/knowledge-bases",
            json={"name": "Handbook"},
            headers=headers,
        )
        kb_id = response.json().get("id", "")
        ok &= _check("create knowledge base", response.status_code == 201)

        # --- upload & ingest -------------------------------------------------
        response = client.post(
            f"/api/v1/knowledge-bases/{kb_id}/documents",
            files={"file": ("handbook.md", DOCUMENT.encode(), "text/markdown")},
            headers=headers,
        )
        document = response.json()
        ok &= _check(
            "upload markdown",
            response.status_code == 201
            and document.get("status") == DocumentStatus.UPLOADED.value,
            f"status={document.get('status')}",
        )

        handlers = default_handlers(
            storage=app.state.storage,
            chunking_config=ChunkingConfig(
                chunk_size=settings.chunk_size, overlap=settings.chunk_overlap
            ),
            embedding_provider=build_embedding_provider(settings),
        )
        processed = run_worker(
            app.state.db,
            handlers=handlers,
            worker_id="smoke",
            poll_interval_seconds=0.1,
            lock_timeout=timedelta(seconds=settings.job_lock_timeout_seconds),
            once=True,
        )
        response = client.get(
            f"/api/v1/knowledge-bases/{kb_id}/documents/{document['id']}", headers=headers
        )
        doc_status = response.json().get("status")
        ok &= _check(
            "worker ingests to READY",
            processed == 1 and doc_status == DocumentStatus.READY.value,
            f"processed={processed}, status={doc_status}",
        )

        # --- retrieval --------------------------------------------------------
        response = client.post(
            f"/api/v1/knowledge-bases/{kb_id}/search",
            json={"query": "reset my password", "top_k": 5},
            headers=headers,
        )
        candidates = response.json().get("candidates", [])
        top_heading = candidates[0].get("heading") if candidates else None
        ok &= _check(
            "hybrid search returns cited candidates",
            response.status_code == 200
            and bool(candidates)
            and all(c.get("filename") == "handbook.md" for c in candidates),
            f"{len(candidates)} candidates, top heading={top_heading}",
        )

        # --- streaming chat with citations -----------------------------------
        response = client.post(
            f"/api/v1/knowledge-bases/{kb_id}/conversations", json={}, headers=headers
        )
        conversation_id = response.json().get("id", "")
        response = client.post(
            f"/api/v1/conversations/{conversation_id}/messages",
            json={"content": QUESTION},
            headers=headers,
        )
        events = _sse_events(response.text)
        event_names = [name for name, _ in events]
        completed = next((data for name, data in events if name == "completed"), {})
        citations = completed.get("citations", [])
        ok &= _check(
            "SSE answer: meta→retrieval→delta…→completed",
            response.status_code == 200
            and event_names[0] == "meta"
            and "retrieval" in event_names
            and "delta" in event_names
            and event_names[-1] == "completed",
            f"events={event_names[:3]}…({len(event_names)} total)",
        )
        ok &= _check(
            "answer carries resolvable citations",
            bool(citations) and all(c.get("filename") == "handbook.md" for c in citations),
            f"{len(citations)} citations, refused={completed.get('refused')}",
        )

        # --- refusal on weak evidence ----------------------------------------
        response = client.post(
            f"/api/v1/conversations/{conversation_id}/messages",
            json={"content": UNANSWERABLE},
            headers=headers,
        )
        events = _sse_events(response.text)
        completed = next((data for name, data in events if name == "completed"), {})
        ok &= _check(
            "unanswerable question is refused (no LLM hallucination)",
            completed.get("refused") is True and completed.get("citations") == [],
        )

        # --- observability surface -------------------------------------------
        response = client.get("/metrics")
        ok &= _check(
            "/metrics exposes request + retrieval series",
            response.status_code == 200
            and "askdocs_http_requests_total" in response.text
            and "askdocs_retrieval_duration_seconds" in response.text,
        )

        # --- evaluation suite -------------------------------------------------
        reports = tmp_path / "reports"
        exit_code = evaluation_main(["--output-dir", str(reports)])
        report_json = reports / "evaluation-report.json"
        summary = ""
        configs = []
        if report_json.exists():
            data = json.loads(report_json.read_text(encoding="utf-8"))
            configs = data.get("configs", [])
            if configs:
                first = configs[0]
                summary = (
                    f"{first.get('config')}: Recall@5={first.get('recall_at_5')}, "
                    f"MRR@10={first.get('mrr_at_10')}, "
                    f"refusal={first.get('refusal_accuracy')}"
                )
        ok &= _check(
            "evaluation suite runs and writes reports",
            exit_code == 0 and report_json.exists() and bool(configs),
            summary,
        )

    finally:
        # Dispose before rmtree: SQLite holds the file open on Windows.
        if app is not None:
            app.state.db.dispose()
        shutil.rmtree(tmp_dir, ignore_errors=True)

    print("\nSMOKE " + ("PASSED" if ok else "FAILED"))
    return ok


if __name__ == "__main__":
    try:
        sys.exit(0 if run() else 1)
    except Exception:
        traceback.print_exc()
        print("\nSMOKE FAILED (exception)")
        sys.exit(1)
