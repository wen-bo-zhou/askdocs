"""Command line interface for the evaluation harness.

``uv run python -m askdocs.evaluation`` runs the built-in sample dataset and
writes ``evaluation-report.json`` / ``evaluation-report.md``; ``--dataset``
and ``--corpus`` point it at a custom JSONL pair (same format as the sample).
"""

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

from askdocs.config import get_settings
from askdocs.evaluation.dataset import (
    DatasetError,
    load_corpus,
    load_dataset,
    load_sample_corpus,
    load_sample_dataset,
)
from askdocs.evaluation.report import report_to_json, report_to_markdown
from askdocs.evaluation.runner import ALL_CONFIGS, run_evaluation

DEFAULT_OUTPUT_DIR = "reports/evaluation"
JSON_REPORT_NAME = "evaluation-report.json"
MARKDOWN_REPORT_NAME = "evaluation-report.md"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m askdocs.evaluation",
        description="Run the AskDocs retrieval/answer evaluation harness.",
    )
    parser.add_argument(
        "--dataset",
        type=Path,
        default=None,
        help="JSONL evaluation cases (default: the built-in sample dataset)",
    )
    parser.add_argument(
        "--corpus",
        type=Path,
        default=None,
        help="JSONL corpus documents (default: the built-in sample corpus)",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(DEFAULT_OUTPUT_DIR),
        help=f"directory for the JSON/Markdown reports (default: {DEFAULT_OUTPUT_DIR})",
    )
    parser.add_argument(
        "--configs",
        default=",".join(ALL_CONFIGS),
        help=f"comma-separated retrieval configurations (default: {','.join(ALL_CONFIGS)})",
    )
    parser.add_argument(
        "--min-evidence-score",
        type=float,
        default=None,
        help="refusal gate threshold (default: ASKDOCS_CHAT_MIN_EVIDENCE_SCORE setting)",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        if args.dataset is None:
            cases = load_sample_dataset()
            dataset_name = "sample (built-in)"
        else:
            cases = load_dataset(args.dataset)
            dataset_name = str(args.dataset)
        corpus = load_sample_corpus() if args.corpus is None else load_corpus(args.corpus)
        configs = [name.strip() for name in args.configs.split(",") if name.strip()]
        threshold = (
            args.min_evidence_score
            if args.min_evidence_score is not None
            else get_settings().chat_min_evidence_score
        )
        report = run_evaluation(
            cases=cases,
            corpus=corpus,
            configs=configs,
            min_evidence_score=threshold,
            dataset_name=dataset_name,
        )
    except (DatasetError, ValueError, OSError) as exc:
        print(f"evaluation failed: {exc}", file=sys.stderr)
        return 2

    args.output_dir.mkdir(parents=True, exist_ok=True)
    json_path = args.output_dir / JSON_REPORT_NAME
    markdown_path = args.output_dir / MARKDOWN_REPORT_NAME
    json_path.write_text(report_to_json(report), encoding="utf-8")
    markdown_path.write_text(report_to_markdown(report), encoding="utf-8")

    header = f"{'config':<16} {'Recall@5':>9} {'MRR@10':>8} {'Refusal':>8} {'Citation':>9}"
    print(header)
    for summary in report.summaries:
        citation = (
            f"{summary.citation_hit_rate:>9.3f}"
            if summary.citation_hit_rate is not None
            else f"{'—':>9}"
        )
        print(
            f"{summary.config:<16} {summary.recall_at_5:>9.3f} {summary.mrr_at_10:>8.3f} "
            f"{summary.refusal_accuracy:>8.3f} {citation}"
        )
    print(f"\nreports written to {json_path} and {markdown_path}")
    return 0
