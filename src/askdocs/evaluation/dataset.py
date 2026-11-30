"""Evaluation dataset format: JSONL cases plus a JSONL corpus.

A dataset is two newline-delimited JSON files:

* **corpus** — one document per line, the knowledge the questions run
  against::

      {"knowledge_base": "it-support", "filename": "it-faq.md", "content": "# IT FAQ\\n..."}

  ``knowledge_base`` is a logical name (the harness creates one knowledge
  base per distinct name); ``filename`` must end in ``.md`` because the
  corpus is ingested through the real markdown parsing/chunking pipeline;
  ``content`` is the raw markdown.

* **cases** — one question per line::

      {"id": "reset-password",
       "question": "How do I reset my password?",
       "knowledge_base": "it-support",
       "answerable": true,
       "expected": [{"document": "it-faq.md", "chunk_contains": "reset your password"}]}

  ``knowledge_base`` is the *accessible* knowledge base for this question —
  the same question asked against a knowledge base that does not cover it is
  a different, unanswerable case (that is how permission-scoping is
  evaluated). ``answerable`` declares ground truth: answerable cases carry
  one or more ``expected`` entries naming the document (and optionally a
  substring the matching chunk must contain, case-insensitively); a case
  with ``answerable: false`` must carry no expectations.

Every validation error raises ``DatasetError`` naming the file and line.
"""

import json
from dataclasses import dataclass
from importlib import resources
from pathlib import Path
from typing import Any

SAMPLE_PACKAGE = "askdocs.evaluation"
SAMPLE_DIR = "sample"
SAMPLE_CORPUS_NAME = "corpus.jsonl"
SAMPLE_DATASET_NAME = "cases.jsonl"


class DatasetError(ValueError):
    """The dataset or corpus is malformed; the message names file and line."""


@dataclass(frozen=True)
class CorpusDocument:
    knowledge_base: str
    filename: str
    content: str


@dataclass(frozen=True)
class Expectation:
    """One expected source for an answerable question."""

    document: str
    chunk_contains: str | None = None


@dataclass(frozen=True)
class EvalCase:
    id: str
    question: str
    knowledge_base: str
    answerable: bool
    expectations: tuple[Expectation, ...]


def _require_str(record: dict[str, Any], field: str, *, where: str) -> str:
    value = record.get(field)
    if not isinstance(value, str) or not value.strip():
        raise DatasetError(f"{where}: field {field!r} must be a non-empty string")
    return value.strip()


def _parse_lines(text: str, *, source: str) -> list[tuple[int, dict[str, Any]]]:
    records = []
    for lineno, line in enumerate(text.splitlines(), start=1):
        if not line.strip():
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError as exc:
            raise DatasetError(f"{source}:{lineno}: invalid JSON: {exc.msg}") from exc
        if not isinstance(record, dict):
            raise DatasetError(f"{source}:{lineno}: each line must be a JSON object")
        records.append((lineno, record))
    if not records:
        raise DatasetError(f"{source}: no records found")
    return records


def parse_corpus(text: str, *, source: str = "corpus") -> list[CorpusDocument]:
    documents = []
    seen: set[tuple[str, str]] = set()
    for lineno, record in _parse_lines(text, source=source):
        where = f"{source}:{lineno}"
        kb = _require_str(record, "knowledge_base", where=where)
        filename = _require_str(record, "filename", where=where)
        content = _require_str(record, "content", where=where)
        if not filename.endswith(".md"):
            raise DatasetError(
                f"{where}: filename {filename!r} must end in .md — the evaluation "
                "corpus is ingested through the markdown pipeline"
            )
        key = (kb, filename)
        if key in seen:
            raise DatasetError(f"{where}: duplicate document {filename!r} in {kb!r}")
        seen.add(key)
        documents.append(CorpusDocument(knowledge_base=kb, filename=filename, content=content))
    return documents


def parse_dataset(text: str, *, source: str = "dataset") -> list[EvalCase]:
    cases = []
    seen_ids: set[str] = set()
    for lineno, record in _parse_lines(text, source=source):
        where = f"{source}:{lineno}"
        case_id = _require_str(record, "id", where=where)
        if case_id in seen_ids:
            raise DatasetError(f"{where}: duplicate case id {case_id!r}")
        seen_ids.add(case_id)
        question = _require_str(record, "question", where=where)
        kb = _require_str(record, "knowledge_base", where=where)
        answerable = record.get("answerable")
        if not isinstance(answerable, bool):
            raise DatasetError(f"{where}: field 'answerable' must be a boolean")
        raw_expected = record.get("expected", [])
        if not isinstance(raw_expected, list):
            raise DatasetError(f"{where}: field 'expected' must be a list")
        expectations = tuple(
            _parse_expectation(entry, where=f"{where} expected[{index}]")
            for index, entry in enumerate(raw_expected)
        )
        if answerable and not expectations:
            raise DatasetError(
                f"{where}: an answerable case needs at least one expected document"
            )
        if not answerable and expectations:
            raise DatasetError(
                f"{where}: an unanswerable case must not carry expected documents"
            )
        cases.append(
            EvalCase(
                id=case_id,
                question=question,
                knowledge_base=kb,
                answerable=answerable,
                expectations=expectations,
            )
        )
    return cases


def _parse_expectation(record: Any, *, where: str) -> Expectation:
    if not isinstance(record, dict):
        raise DatasetError(f"{where}: each expected entry must be a JSON object")
    document = _require_str(record, "document", where=where)
    chunk_contains = record.get("chunk_contains")
    if chunk_contains is not None and (
        not isinstance(chunk_contains, str) or not chunk_contains.strip()
    ):
        raise DatasetError(f"{where}: 'chunk_contains' must be a non-empty string")
    return Expectation(
        document=document,
        chunk_contains=chunk_contains.strip() if chunk_contains else None,
    )


def load_corpus(path: str | Path) -> list[CorpusDocument]:
    path = Path(path)
    return parse_corpus(path.read_text(encoding="utf-8"), source=str(path))


def load_dataset(path: str | Path) -> list[EvalCase]:
    path = Path(path)
    return parse_dataset(path.read_text(encoding="utf-8"), source=str(path))


def _sample_text(name: str) -> str:
    return (
        resources.files(SAMPLE_PACKAGE)
        .joinpath(f"{SAMPLE_DIR}/{name}")
        .read_text(encoding="utf-8")
    )


def load_sample_corpus() -> list[CorpusDocument]:
    """The built-in sample corpus (used when the CLI gets no ``--corpus``)."""
    return parse_corpus(_sample_text(SAMPLE_CORPUS_NAME), source=f"sample/{SAMPLE_CORPUS_NAME}")


def load_sample_dataset() -> list[EvalCase]:
    """The built-in sample cases (used when the CLI gets no ``--dataset``)."""
    return parse_dataset(_sample_text(SAMPLE_DATASET_NAME), source=f"sample/{SAMPLE_DATASET_NAME}")
