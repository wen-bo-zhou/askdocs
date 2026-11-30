"""Provider interface contracts and the deterministic fakes (S07).

The fakes are what local dev and CI run, so their determinism and
distinguishability are contractual: same text → same vector everywhere,
different texts → different vectors, batch order preserved. The abstract
interfaces must not be instantiable without their methods.
"""

import math

import pytest

from askdocs.config import Settings
from askdocs.indexing import cosine_similarity
from askdocs.providers import (
    ChatMessage,
    EmbeddingProvider,
    FakeEmbeddingProvider,
    FakeLLMProvider,
    FakeRerankerProvider,
    LLMProvider,
    ProviderError,
    RerankerProvider,
    build_embedding_provider,
    build_llm_provider,
)

SAMPLE_TEXTS = [
    "reimbursement policy for meals and travel",
    "deploying the service to production Kubernetes",
    "onboarding checklist for new engineers",
    "quarterly revenue by region and segment",
    "how to reset your single sign-on password",
]


# --- EmbeddingProvider contract, exercised through the fake ---------------


def test_fake_embedding_is_deterministic_across_instances() -> None:
    first = FakeEmbeddingProvider(dimension=64)
    second = FakeEmbeddingProvider(dimension=64)
    for text in SAMPLE_TEXTS:
        assert first.embed([text]) == second.embed([text])
        assert first.embed([text])[0] == first.embed([text])[0]


def test_fake_embedding_same_text_same_vector_different_texts_differ() -> None:
    provider = FakeEmbeddingProvider(dimension=64)
    vectors = provider.embed(SAMPLE_TEXTS)
    # Same text embedded twice lands the identical vector...
    assert provider.embed([SAMPLE_TEXTS[0]])[0] == vectors[0]
    # ...and distinct texts are near-orthogonal, not equal.
    for i, left in enumerate(vectors):
        for right in vectors[i + 1 :]:
            assert left != right
            assert cosine_similarity(left, right) < 0.5


def test_fake_embedding_vectors_are_unit_norm_with_configured_dimension() -> None:
    provider = FakeEmbeddingProvider(dimension=32)
    assert provider.dimension == 32
    assert provider.model == "fake-embedding-v1"
    for vector in provider.embed(SAMPLE_TEXTS):
        assert len(vector) == 32
        assert math.isclose(sum(v * v for v in vector), 1.0, rel_tol=1e-9)


def test_fake_embedding_batch_preserves_order_and_matches_single_calls() -> None:
    provider = FakeEmbeddingProvider(dimension=16)
    batch = provider.embed(SAMPLE_TEXTS)
    assert len(batch) == len(SAMPLE_TEXTS)
    for text, vector in zip(SAMPLE_TEXTS, batch, strict=True):
        assert vector == provider.embed([text])[0]


def test_fake_embedding_empty_batch_is_empty() -> None:
    assert FakeEmbeddingProvider().embed([]) == []


def test_fake_embedding_rejects_empty_texts() -> None:
    provider = FakeEmbeddingProvider()
    with pytest.raises(ValueError, match="non-empty"):
        provider.embed(["real text", "   "])


def test_embed_query_matches_single_document_embedding() -> None:
    provider = FakeEmbeddingProvider(dimension=16)
    assert provider.embed_query("a query") == provider.embed(["a query"])[0]


def test_embedding_interface_is_abstract() -> None:
    with pytest.raises(TypeError):
        EmbeddingProvider()  # type: ignore[abstract]
    with pytest.raises(TypeError):
        RerankerProvider()  # type: ignore[abstract]
    with pytest.raises(TypeError):
        LLMProvider()  # type: ignore[abstract]


# --- RerankerProvider contract --------------------------------------------


def test_fake_reranker_scores_by_query_overlap_in_input_order() -> None:
    reranker = FakeRerankerProvider()
    documents = [
        "Meal reimbursement is capped at 60 per day.",
        "Kubernetes deploys roll out gradually.",
        "Travel days also count toward the meal allowance.",
    ]
    scores = reranker.rerank("meal reimbursement policy", documents)
    assert len(scores) == len(documents)
    # Input order is preserved: scores align with documents, not relevance.
    assert scores[0] == 2 / 3  # "meal" + "reimbursement"
    assert scores[1] == 0.0  # no query terms
    assert scores[2] == 1 / 3  # "meal" only
    assert reranker.rerank("meal reimbursement policy", documents) == scores


def test_fake_reranker_empty_query_scores_zero() -> None:
    assert FakeRerankerProvider().rerank("!!!", ["any document"]) == [0.0]


# --- LLMProvider contract ---------------------------------------------------


def test_fake_llm_is_deterministic_and_scriptable() -> None:
    llm = FakeLLMProvider()
    messages = [ChatMessage(role="user", content="What is the per diem?")]
    first, second = llm.generate(messages), llm.generate(messages)
    assert first == second
    assert llm.model in first  # stable echo identifies the model

    scripted = FakeLLMProvider(responses={"what is the per diem?": "60 USD."})
    assert scripted.generate(messages) == "60 USD."


def test_fake_llm_normalizes_whitespace_for_script_lookup() -> None:
    llm = FakeLLMProvider(responses={"hello there": "hi"})
    assert llm.generate([ChatMessage(role="user", content="  Hello\n THERE  ")]) == "hi"


# --- Provider factory -------------------------------------------------------


def test_factory_builds_fake_provider_from_settings() -> None:
    provider = build_embedding_provider(
        Settings(environment="test", embedding_provider="fake", embedding_dimension=128)
    )
    assert isinstance(provider, FakeEmbeddingProvider)
    assert provider.dimension == 128


def test_factory_rejects_unknown_provider() -> None:
    with pytest.raises(ProviderError, match="unknown embedding provider"):
        build_embedding_provider(Settings(environment="test", embedding_provider="not-a-provider"))


# --- LLM streaming contract (S09) -------------------------------------------


def test_llm_stream_reassembles_to_generate_output() -> None:
    """The default ``stream`` chunks ``generate``'s output losslessly — the
    invariant the SSE layer relies on when it concatenates deltas."""
    llm = FakeLLMProvider()
    messages = [ChatMessage(role="user", content="Summarise the deploy runbook in detail.")]
    streamed = "".join(llm.stream(messages))
    assert streamed == llm.generate(messages)


def test_llm_stream_yields_multiple_pieces_for_long_text() -> None:
    long_answer = " ".join(f"word{i}" for i in range(40))
    llm = FakeLLMProvider(responses={"q": long_answer})
    pieces = list(llm.stream([ChatMessage(role="user", content="q")]))
    assert len(pieces) > 1
    assert "".join(pieces) == long_answer


def test_llm_stream_honours_scripted_responses() -> None:
    llm = FakeLLMProvider(responses={"what is the per diem?": "60 USD per day [1]."})
    pieces = list(llm.stream([ChatMessage(role="user", content="What is the per diem?")]))
    assert "".join(pieces) == "60 USD per day [1]."


def test_llm_stream_of_empty_completion_yields_nothing() -> None:
    llm = FakeLLMProvider(responses={"q": ""})
    assert list(llm.stream([ChatMessage(role="user", content="q")])) == []


def test_llm_stream_is_deterministic() -> None:
    llm = FakeLLMProvider()
    messages = [ChatMessage(role="user", content="Stream me twice.")]
    assert list(llm.stream(messages)) == list(llm.stream(messages))


def test_llm_factory_builds_fake_and_rejects_unknown() -> None:
    provider = build_llm_provider(Settings(environment="test", llm_provider="fake"))
    assert isinstance(provider, FakeLLMProvider)
    with pytest.raises(ProviderError, match="unknown llm provider"):
        build_llm_provider(Settings(environment="test", llm_provider="not-a-provider"))
