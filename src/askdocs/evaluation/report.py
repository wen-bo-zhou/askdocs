"""Render an ``EvaluationReport`` as JSON (machine) and Markdown (human)."""

import json
from dataclasses import asdict
from typing import Any

from askdocs.evaluation.metrics import CaseResult, ConfigSummary
from askdocs.evaluation.runner import EvaluationReport


def report_to_dict(report: EvaluationReport) -> dict[str, Any]:
    return {
        "generated_at": report.generated_at,
        "dataset": report.dataset_name,
        "min_evidence_score": report.min_evidence_score,
        "corpus": {
            "knowledge_bases": report.corpus.knowledge_bases,
            "documents": report.corpus.documents,
            "chunks": report.corpus.chunks,
        },
        "configs": [asdict(summary) for summary in report.summaries],
        "results": [asdict(result) for result in report.results],
    }


def report_to_json(report: EvaluationReport) -> str:
    return json.dumps(report_to_dict(report), indent=2, ensure_ascii=False) + "\n"


def _fmt(value: float | None) -> str:
    return "—" if value is None else f"{value:.3f}"


def _summary_row(summary: ConfigSummary) -> str:
    return (
        f"| {summary.config} | {_fmt(summary.recall_at_5)} | {_fmt(summary.mrr_at_10)} "
        f"| {_fmt(summary.refusal_accuracy)} | {_fmt(summary.citation_hit_rate)} "
        f"| {summary.false_refusals} | {summary.missed_refusals} |"
    )


def _case_row(result: CaseResult) -> str:
    if not result.answerable:
        recall = rr = rank = "—"
    else:
        recall = _fmt(result.recall_at_5)
        rr = _fmt(result.reciprocal_rank)
        rank = str(result.first_relevant_rank) if result.first_relevant_rank else "—"
    citation = "—" if result.citation_hit is None else ("✓" if result.citation_hit else "✗")
    outcome = "refused" if result.refused else "answered"
    verdict = "✓" if result.refusal_correct else "✗"
    return (
        f"| {result.case_id} | {'yes' if result.answerable else 'no'} | {outcome} {verdict} "
        f"| {recall} | {rr} | {rank} | {citation} |"
    )


def report_to_markdown(report: EvaluationReport) -> str:
    corpus = report.corpus
    lines = [
        "# AskDocs evaluation report",
        "",
        f"- Dataset: `{report.dataset_name}` "
        f"({report.summaries[0].cases} cases: "
        f"{report.summaries[0].answerable} answerable, "
        f"{report.summaries[0].unanswerable} unanswerable)",
        f"- Corpus: {corpus.knowledge_bases} knowledge bases, "
        f"{corpus.documents} documents, {corpus.chunks} chunks",
        f"- Generated: {report.generated_at}",
        f"- Refusal gate: top-candidate evidence score ≥ {report.min_evidence_score} "
        "(reranker score, uniform across configurations)",
        "",
        "## Configuration comparison",
        "",
        "| Config | Recall@5 | MRR@10 | Refusal accuracy | Citation hit rate "
        "| False refusals | Missed refusals |",
        "|---|---|---|---|---|---|---|",
        *(_summary_row(summary) for summary in report.summaries),
        "",
        "Recall@5 and MRR@10 average over answerable cases; refusal accuracy over all "
        "cases; citation hit rate over answered answerable cases. False refusals are "
        "answerable questions the gate rejected; missed refusals are unanswerable "
        "questions it let through.",
        "",
        "## Per-case results",
    ]
    for summary in report.summaries:
        lines += [
            "",
            f"### {summary.config}",
            "",
            "| Case | Answerable | Outcome | Recall@5 | RR | First relevant rank "
            "| Citation hit |",
            "|---|---|---|---|---|---|---|",
            *(
                _case_row(result)
                for result in report.results
                if result.config == summary.config
            ),
        ]
    lines.append("")
    return "\n".join(lines)
