"""S10 evaluation harness tests.

Three layers:

* metric math on synthetic rankings (recall, MRR, refusal, citation);
* JSONL dataset/corpus parsing, including the built-in sample's internal
  consistency (every case's knowledge base and expected document exists);
* the end-to-end runner on the sample dataset — deterministic, because every
  provider is a deterministic fake — plus report rendering and the CLI.
"""

import json

import pytest

from askdocs.evaluation.cli import JSON_REPORT_NAME, MARKDOWN_REPORT_NAME, main
from askdocs.evaluation.dataset import (
    DatasetError,
    Expectation,
    load_sample_corpus,
    load_sample_dataset,
    parse_corpus,
    parse_dataset,
)
from askdocs.evaluation.metrics import (
    CaseResult,
    RankedItem,
    citation_hit,
    first_relevant_rank,
    recall_at_k,
    reciprocal_rank_at_k,
    refusal_correct,
    summarize,
)
from askdocs.evaluation.report import report_to_dict, report_to_json, report_to_markdown
from askdocs.evaluation.runner import ALL_CONFIGS, run_evaluation

GUIDE = Expectation(document="guide.md", chunk_contains="password")
POLICY = Expectation(document="policy.md")


def item(document: str, text: str = "") -> RankedItem:
    return RankedItem(document=document, text=text)


# --------------------------------------------------------------------------
# Metric math
# --------------------------------------------------------------------------


def test_recall_at_k_hit_within_k() -> None:
    items = [item("a.md"), item("guide.md", "the password rules"), item("b.md")]
    assert recall_at_k(items, [GUIDE], k=5) == 1.0


def test_recall_at_k_miss_beyond_k() -> None:
    items = [item("a.md"), item("b.md"), item("guide.md", "the password rules")]
    assert recall_at_k(items, [GUIDE], k=2) == 0.0


def test_recall_at_k_partial_over_multiple_expectations() -> None:
    items = [item("guide.md", "the password rules")]
    assert recall_at_k(items, [GUIDE, POLICY], k=5) == 0.5


def test_recall_at_k_chunk_substring_must_match() -> None:
    items = [item("guide.md", "billing and invoices")]
    assert recall_at_k(items, [GUIDE], k=5) == 0.0


def test_recall_at_k_chunk_substring_is_case_insensitive() -> None:
    items = [item("guide.md", "The Password Rules")]
    assert recall_at_k(items, [GUIDE], k=5) == 1.0


def test_recall_at_k_document_without_substring_matches_whole_document() -> None:
    items = [item("policy.md", "anything at all")]
    assert recall_at_k(items, [POLICY], k=5) == 1.0


def test_metrics_reject_empty_expectations() -> None:
    with pytest.raises(ValueError, match="at least one expectation"):
        recall_at_k([item("a.md")], [], k=5)


def test_recall_at_k_rejects_non_positive_k() -> None:
    with pytest.raises(ValueError, match="k must be positive"):
        recall_at_k([item("a.md")], [POLICY], k=0)


def test_reciprocal_rank_is_inverse_of_first_hit() -> None:
    items = [item("a.md"), item("b.md"), item("policy.md")]
    assert reciprocal_rank_at_k(items, [POLICY], k=10) == pytest.approx(1 / 3)


def test_reciprocal_rank_zero_when_absent_or_beyond_k() -> None:
    items = [item("a.md"), item("b.md"), item("policy.md")]
    assert reciprocal_rank_at_k(items, [POLICY], k=2) == 0.0
    assert reciprocal_rank_at_k([item("a.md")], [POLICY], k=10) == 0.0


def test_reciprocal_rank_takes_the_best_matching_expectation() -> None:
    items = [item("guide.md", "the password rules"), item("policy.md")]
    assert reciprocal_rank_at_k(items, [POLICY, GUIDE], k=10) == 1.0


def test_first_relevant_rank() -> None:
    items = [item("a.md"), item("policy.md")]
    assert first_relevant_rank(items, [POLICY]) == 2
    assert first_relevant_rank([item("a.md")], [POLICY]) is None


def test_refusal_correct_truth_table() -> None:
    assert refusal_correct(refused=False, answerable=True)
    assert refusal_correct(refused=True, answerable=False)
    assert not refusal_correct(refused=True, answerable=True)
    assert not refusal_correct(refused=False, answerable=False)


def test_citation_hit() -> None:
    assert citation_hit([item("a.md"), item("guide.md", "the password rules")], [GUIDE])
    assert not citation_hit([item("a.md"), item("guide.md", "billing")], [GUIDE])
    assert not citation_hit([], [GUIDE])


def _case_result(**overrides) -> CaseResult:
    defaults = {
        "case_id": "c1",
        "config": "hybrid",
        "answerable": True,
        "refused": False,
        "refusal_correct": True,
        "recall_at_5": 1.0,
        "reciprocal_rank": 1.0,
        "first_relevant_rank": 1,
        "answered": True,
        "citation_hit": True,
        "candidates": 10,
    }
    return CaseResult(**(defaults | overrides))


def test_summarize_aggregates_each_metric_over_its_population() -> None:
    results = [
        _case_result(case_id="a", recall_at_5=1.0, reciprocal_rank=1.0),
        _case_result(
            case_id="b", recall_at_5=0.0, reciprocal_rank=0.0,
            refused=True, refusal_correct=False, answered=False, citation_hit=None,
        ),
        _case_result(
            case_id="c", answerable=False, recall_at_5=None, reciprocal_rank=None,
            first_relevant_rank=None, refused=True, answered=False, citation_hit=None,
        ),
        _case_result(
            case_id="d", answerable=False, refused=True,
            recall_at_5=None, reciprocal_rank=None, first_relevant_rank=None,
            answered=False, citation_hit=None,
        ),
    ]
    summary = summarize("hybrid", results)
    assert summary.cases == 4
    assert summary.answerable == 2
    assert summary.unanswerable == 2
    assert summary.recall_at_5 == 0.5
    assert summary.mrr_at_10 == 0.5
    assert summary.refusal_accuracy == 0.75
    # citation hit rate is over answered answerable cases only: just case "a".
    assert summary.citation_hit_rate == 1.0
    assert summary.false_refusals == 1
    assert summary.missed_refusals == 0


def test_summarize_citation_rate_none_when_everything_refused() -> None:
    results = [
        _case_result(refused=True, refusal_correct=False, answered=False, citation_hit=None)
    ]
    assert summarize("hybrid", results).citation_hit_rate is None


def test_summarize_rejects_empty_results() -> None:
    with pytest.raises(ValueError, match="empty result set"):
        summarize("hybrid", [])


# --------------------------------------------------------------------------
# Dataset parsing
# --------------------------------------------------------------------------


def test_parse_dataset_roundtrip() -> None:
    text = (
        '{"id": "q1", "question": "How?", "knowledge_base": "kb", "answerable": true,'
        ' "expected": [{"document": "a.md", "chunk_contains": "x"}]}\n'
        '{"id": "q2", "question": "What?", "knowledge_base": "kb", "answerable": false}\n'
    )
    cases = parse_dataset(text)
    assert len(cases) == 2
    assert cases[0].expectations == (Expectation(document="a.md", chunk_contains="x"),)
    assert cases[1].answerable is False
    assert cases[1].expectations == ()


def test_parse_dataset_rejects_invalid_json_with_line_number() -> None:
    with pytest.raises(DatasetError, match=r"dataset:2: invalid JSON"):
        parse_dataset('{"id": "q1"}\n{not json}\n')


def test_parse_dataset_rejects_non_object_lines() -> None:
    with pytest.raises(DatasetError, match="must be a JSON object"):
        parse_dataset('["not", "an", "object"]\n')


def test_parse_dataset_rejects_missing_fields() -> None:
    with pytest.raises(DatasetError, match="'question'"):
        parse_dataset('{"id": "q1", "knowledge_base": "kb", "answerable": false}\n')


def test_parse_dataset_rejects_duplicate_ids() -> None:
    line = '{"id": "q1", "question": "How?", "knowledge_base": "kb", "answerable": false}'
    with pytest.raises(DatasetError, match="duplicate case id"):
        parse_dataset(f"{line}\n{line}\n")


def test_parse_dataset_answerable_requires_expectations() -> None:
    text = '{"id": "q1", "question": "How?", "knowledge_base": "kb", "answerable": true}\n'
    with pytest.raises(DatasetError, match="at least one expected document"):
        parse_dataset(text)


def test_parse_dataset_unanswerable_forbids_expectations() -> None:
    text = (
        '{"id": "q1", "question": "How?", "knowledge_base": "kb", "answerable": false,'
        ' "expected": [{"document": "a.md"}]}\n'
    )
    with pytest.raises(DatasetError, match="must not carry expected documents"):
        parse_dataset(text)


def test_parse_corpus_roundtrip() -> None:
    text = '{"knowledge_base": "kb", "filename": "a.md", "content": "# A\\n\\ntext"}\n'
    documents = parse_corpus(text)
    assert documents[0].knowledge_base == "kb"
    assert documents[0].filename == "a.md"


def test_parse_corpus_rejects_duplicates_and_non_markdown() -> None:
    line = '{"knowledge_base": "kb", "filename": "a.md", "content": "text"}'
    with pytest.raises(DatasetError, match="duplicate document"):
        parse_corpus(f"{line}\n{line}\n")
    with pytest.raises(DatasetError, match=r"must end in \.md"):
        parse_corpus('{"knowledge_base": "kb", "filename": "a.pdf", "content": "text"}\n')


def test_sample_dataset_is_consistent_with_sample_corpus() -> None:
    corpus = load_sample_corpus()
    cases = load_sample_dataset()
    assert len(corpus) == 5
    assert len(cases) == 9
    kb_documents: dict[str, set[str]] = {}
    for document in corpus:
        kb_documents.setdefault(document.knowledge_base, set()).add(document.filename)
    for case in cases:
        assert case.knowledge_base in kb_documents, case.id
        for expectation in case.expectations:
            assert expectation.document in kb_documents[case.knowledge_base], case.id
    assert sum(1 for case in cases if case.answerable) == 6
    assert sum(1 for case in cases if not case.answerable) == 3


# --------------------------------------------------------------------------
# End-to-end runner (deterministic: every provider is a fake)
# --------------------------------------------------------------------------


@pytest.fixture(scope="module")
def sample_report():
    return run_evaluation(
        cases=load_sample_dataset(),
        corpus=load_sample_corpus(),
        min_evidence_score=0.1,
        dataset_name="sample-test",
    )


def test_run_evaluation_covers_every_config_and_case(sample_report) -> None:
    assert [summary.config for summary in sample_report.summaries] == list(ALL_CONFIGS)
    assert len(sample_report.results) == len(ALL_CONFIGS) * 9
    assert sample_report.corpus.knowledge_bases == 2
    assert sample_report.corpus.documents == 5
    assert sample_report.corpus.chunks > 10


def test_sample_metrics_are_perfect_on_the_covered_corpus(sample_report) -> None:
    # The sample corpus answers every answerable question with clear lexical
    # evidence and nothing for the unanswerable ones, so a healthy pipeline
    # saturates every metric; a regression in retrieval, gating, or citations
    # shows up here immediately.
    for summary in sample_report.summaries:
        assert summary.recall_at_5 == 1.0, summary.config
        assert summary.mrr_at_10 == 1.0, summary.config
        assert summary.refusal_accuracy == 1.0, summary.config
        assert summary.citation_hit_rate == 1.0, summary.config
        assert summary.false_refusals == 0
        assert summary.missed_refusals == 0


def test_permission_scoped_case_is_refused_in_every_config(sample_report) -> None:
    # The HR vacation question asked against the it-support knowledge base:
    # permission-safe retrieval finds nothing, so the gate must refuse.
    results = [r for r in sample_report.results if r.case_id == "vacation-from-it"]
    assert len(results) == len(ALL_CONFIGS)
    assert all(r.refused for r in results)


def test_run_evaluation_is_deterministic() -> None:
    kwargs = {
        "cases": load_sample_dataset(),
        "corpus": load_sample_corpus(),
        "configs": ("pure-vector",),
        "min_evidence_score": 0.1,
    }
    first = run_evaluation(**kwargs)
    second = run_evaluation(**kwargs)
    assert first.summaries == second.summaries
    assert first.results == second.results


def test_run_evaluation_with_a_config_subset() -> None:
    report = run_evaluation(
        cases=load_sample_dataset(),
        corpus=load_sample_corpus(),
        configs=("hybrid+rerank",),
        min_evidence_score=0.1,
    )
    assert [summary.config for summary in report.summaries] == ["hybrid+rerank"]
    assert len(report.results) == 9


def test_run_evaluation_rejects_unknown_config() -> None:
    with pytest.raises(ValueError, match="unknown configurations"):
        run_evaluation(
            cases=load_sample_dataset(),
            corpus=load_sample_corpus(),
            configs=("bm25-only",),
        )


def test_run_evaluation_rejects_case_with_unknown_knowledge_base() -> None:
    cases = parse_dataset(
        '{"id": "q1", "question": "How?", "knowledge_base": "nowhere",'
        ' "answerable": false}\n'
    )
    with pytest.raises(DatasetError, match="nowhere"):
        run_evaluation(cases=cases, corpus=load_sample_corpus())


# --------------------------------------------------------------------------
# Reports and CLI
# --------------------------------------------------------------------------


def test_report_to_dict_and_json(sample_report) -> None:
    data = report_to_dict(sample_report)
    assert data["dataset"] == "sample-test"
    assert data["min_evidence_score"] == 0.1
    assert data["corpus"]["documents"] == 5
    assert len(data["configs"]) == 3
    assert len(data["results"]) == 27
    parsed = json.loads(report_to_json(sample_report))
    assert parsed == data


def test_report_to_markdown_renders_comparison_and_cases(sample_report) -> None:
    markdown = report_to_markdown(sample_report)
    assert "## Configuration comparison" in markdown
    assert "| Config | Recall@5 | MRR@10 | Refusal accuracy | Citation hit rate" in markdown
    for config in ALL_CONFIGS:
        assert f"### {config}" in markdown
    assert "vacation-from-it" in markdown
    assert "sample-test" in markdown


def test_cli_writes_reports(sample_report, tmp_path, capsys) -> None:
    output_dir = tmp_path / "out"
    exit_code = main(["--output-dir", str(output_dir)])
    assert exit_code == 0
    json_path = output_dir / JSON_REPORT_NAME
    markdown_path = output_dir / MARKDOWN_REPORT_NAME
    assert json_path.is_file()
    assert markdown_path.is_file()
    data = json.loads(json_path.read_text(encoding="utf-8"))
    assert [config["config"] for config in data["configs"]] == list(ALL_CONFIGS)
    stdout = capsys.readouterr().out
    assert "pure-vector" in stdout
    assert "hybrid+rerank" in stdout


def test_cli_runs_a_custom_dataset(tmp_path) -> None:
    corpus = tmp_path / "corpus.jsonl"
    corpus.write_text(
        '{"knowledge_base": "kb", "filename": "a.md",'
        ' "content": "# A\\n\\n## Alpha\\n\\nThe alpha protocol uses port 4444."}\n',
        encoding="utf-8",
    )
    dataset = tmp_path / "cases.jsonl"
    dataset.write_text(
        '{"id": "alpha-port", "question": "Which port does the alpha protocol use?",'
        ' "knowledge_base": "kb", "answerable": true,'
        ' "expected": [{"document": "a.md", "chunk_contains": "4444"}]}\n',
        encoding="utf-8",
    )
    exit_code = main(
        [
            "--dataset", str(dataset),
            "--corpus", str(corpus),
            "--configs", "pure-vector,hybrid",
            "--output-dir", str(tmp_path / "out"),
        ]
    )
    assert exit_code == 0
    data = json.loads(
        (tmp_path / "out" / JSON_REPORT_NAME).read_text(encoding="utf-8")
    )
    assert [config["config"] for config in data["configs"]] == ["pure-vector", "hybrid"]
    assert data["configs"][0]["recall_at_5"] == 1.0


def test_cli_fails_cleanly_on_missing_and_malformed_datasets(tmp_path, capsys) -> None:
    missing = main(["--dataset", str(tmp_path / "nope.jsonl"), "--output-dir", str(tmp_path)])
    assert missing == 2
    assert "evaluation failed" in capsys.readouterr().err
    malformed = tmp_path / "bad.jsonl"
    malformed.write_text("{not json}\n", encoding="utf-8")
    assert main(["--dataset", str(malformed), "--output-dir", str(tmp_path)]) == 2
    assert "invalid JSON" in capsys.readouterr().err
