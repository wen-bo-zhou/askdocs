"""Retrieval and answer quality metrics — pure functions over ranked items.

The metrics (definitions match the report the harness emits):

* ``recall_at_k`` — for an answerable case, the fraction of expected sources
  that appear in the top ``k`` retrieved items. A single expected document
  makes this a hit rate: 1.0 when the document is retrieved, else 0.0.
* ``reciprocal_rank_at_k`` (MRR when averaged) — 1/rank of the first expected
  source within the top ``k``, 0.0 when none appears.
* ``refusal_correct`` — the refusal gate agrees with ground truth: answerable
  questions get an answer, unanswerable ones get a refusal.
* ``citation_hit`` — at least one citation in the generated answer resolves
  to an expected source. Only meaningful for answered cases; the harness
  aggregates it over answered *answerable* cases.

Expectation matching is two-level: the item's document must equal the
expectation's ``document`` (filename), and when ``chunk_contains`` is set the
item's text must contain that substring (case-insensitively) — so a case can
pin the exact section, not just the file.
"""

from collections.abc import Sequence
from dataclasses import dataclass

from askdocs.evaluation.dataset import Expectation


@dataclass(frozen=True)
class RankedItem:
    """One retrieved item as the metrics see it: source document and text."""

    document: str
    text: str


def expectation_matches(item: RankedItem, expectation: Expectation) -> bool:
    if item.document != expectation.document:
        return False
    if expectation.chunk_contains is None:
        return True
    return expectation.chunk_contains.lower() in item.text.lower()


def _check_expectations(expectations: Sequence[Expectation]) -> None:
    if not expectations:
        msg = "metrics require at least one expectation (answerable cases only)"
        raise ValueError(msg)


def first_relevant_rank(
    items: Sequence[RankedItem], expectations: Sequence[Expectation]
) -> int | None:
    """1-based rank of the first item matching any expectation, else None."""
    _check_expectations(expectations)
    for rank, item in enumerate(items, start=1):
        if any(expectation_matches(item, expectation) for expectation in expectations):
            return rank
    return None


def recall_at_k(
    items: Sequence[RankedItem], expectations: Sequence[Expectation], *, k: int
) -> float:
    """Fraction of expected sources found within the top ``k`` items."""
    _check_expectations(expectations)
    if k <= 0:
        msg = f"k must be positive, got {k}"
        raise ValueError(msg)
    top = items[:k]
    hits = sum(
        1
        for expectation in expectations
        if any(expectation_matches(item, expectation) for item in top)
    )
    return hits / len(expectations)


def reciprocal_rank_at_k(
    items: Sequence[RankedItem], expectations: Sequence[Expectation], *, k: int
) -> float:
    """1/rank of the first expected source within the top ``k``, else 0.0."""
    rank = first_relevant_rank(items[:k], expectations)
    return 1.0 / rank if rank is not None else 0.0


def refusal_correct(*, refused: bool, answerable: bool) -> bool:
    """Ground truth: answerable questions are answered, others refused."""
    return refused != answerable


def citation_hit(
    cited: Sequence[RankedItem], expectations: Sequence[Expectation]
) -> bool:
    """Whether any cited item resolves to an expected source."""
    _check_expectations(expectations)
    return any(
        expectation_matches(item, expectation)
        for item in cited
        for expectation in expectations
    )


@dataclass(frozen=True)
class CaseResult:
    """One case under one retrieval configuration."""

    case_id: str
    config: str
    answerable: bool
    refused: bool
    refusal_correct: bool
    recall_at_5: float | None
    reciprocal_rank: float | None
    first_relevant_rank: int | None
    answered: bool
    citation_hit: bool | None
    candidates: int


@dataclass(frozen=True)
class ConfigSummary:
    """Aggregate metrics for one retrieval configuration.

    * ``recall_at_5`` / ``mrr_at_10`` — means over answerable cases.
    * ``refusal_accuracy`` — mean over all cases.
    * ``citation_hit_rate`` — mean over answered answerable cases (None when
      every answerable case was refused).
    * ``false_refusals`` — answerable cases the gate refused.
    * ``missed_refusals`` — unanswerable cases the gate let through (the
      hallucination-risk direction).
    """

    config: str
    cases: int
    answerable: int
    unanswerable: int
    recall_at_5: float
    mrr_at_10: float
    refusal_accuracy: float
    citation_hit_rate: float | None
    false_refusals: int
    missed_refusals: int


def _mean(values: Sequence[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def summarize(config: str, results: Sequence[CaseResult]) -> ConfigSummary:
    if not results:
        msg = "cannot summarize an empty result set"
        raise ValueError(msg)
    answerable = [r for r in results if r.answerable]
    answered_answerable = [r for r in answerable if r.answered]
    return ConfigSummary(
        config=config,
        cases=len(results),
        answerable=len(answerable),
        unanswerable=len(results) - len(answerable),
        recall_at_5=_mean([r.recall_at_5 for r in answerable if r.recall_at_5 is not None]),
        mrr_at_10=_mean(
            [r.reciprocal_rank for r in answerable if r.reciprocal_rank is not None]
        ),
        refusal_accuracy=_mean([1.0 if r.refusal_correct else 0.0 for r in results]),
        citation_hit_rate=(
            _mean([1.0 if r.citation_hit else 0.0 for r in answered_answerable])
            if answered_answerable
            else None
        ),
        false_refusals=sum(1 for r in answerable if r.refused),
        missed_refusals=sum(1 for r in results if not r.answerable and r.answered),
    )
