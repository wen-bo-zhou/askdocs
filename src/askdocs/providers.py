"""Model provider interfaces and deterministic local fakes.

Three provider families back the product: embeddings (S07 indexing), a
reranker, and the answer LLM (both consumed from S08/S09 on). Production
deployments register HTTP-backed providers (OpenAI, Anthropic, Cohere,
vLLM, …) behind these interfaces; local dev and CI run the deterministic
fakes so the whole pipeline — including ranking and answers — is verifiable
without network access or API keys.

Contract, shared by every provider:

* Failures raise ``ProviderError`` (or the transient-flavoured
  ``ProviderUnavailableError``) so callers can tell "the model failed" from
  a coding bug, and decide whether retrying can help.
* Implementations are stateless after construction and safe to share
  between the worker and request handlers.
* Batch methods preserve input order: result ``i`` belongs to input ``i``.
"""

import hashlib
import math
import re
from abc import ABC, abstractmethod
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field

from askdocs.config import Settings

_TOKEN_RE = re.compile(r"[a-z0-9]+")


class ProviderError(Exception):
    """A provider call failed in a way the caller cannot fix by retrying."""


class ProviderUnavailableError(ProviderError):
    """Transient failure (network, rate limit, upstream outage); retryable."""


class EmbeddingProvider(ABC):
    """Turns texts into dense vectors. ``dimension`` is fixed per model."""

    model: str
    dimension: int

    @abstractmethod
    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        """Embed ``texts`` in order; ``embed([]) == []``.

        Implementations must return one ``dimension``-sized vector per input.
        """

    def embed_query(self, text: str) -> list[float]:
        """Embed a search query. Defaults to single-item ``embed``; adapters
        whose query encoding differs from document encoding override this."""
        return self.embed([text])[0]


class RerankerProvider(ABC):
    """Scores ``(query, document)`` relevance; used to re-order candidates
    that retrieval (S08) produced."""

    model: str

    @abstractmethod
    def rerank(self, query: str, documents: Sequence[str]) -> list[float]:
        """One score per document, input order preserved. Higher = more relevant."""


@dataclass(frozen=True)
class ChatMessage:
    """One turn of an LLM conversation (``role`` is "system"/"user"/"assistant")."""

    role: str
    content: str


class LLMProvider(ABC):
    """The answer generator (S09 streams over this)."""

    model: str

    @abstractmethod
    def generate(
        self,
        messages: Sequence[ChatMessage],
        *,
        temperature: float = 0.0,
        max_tokens: int | None = None,
    ) -> str:
        """Generate a completion for ``messages``."""

    def stream(
        self,
        messages: Sequence[ChatMessage],
        *,
        temperature: float = 0.0,
        max_tokens: int | None = None,
    ) -> Iterator[str]:
        """Yield the completion incrementally; concatenating every yielded
        piece reproduces ``generate``'s output exactly.

        The default implementation generates the full text and re-chunks it
        into small pieces, so every provider streams without extra work;
        adapters with native streaming (SSE from the upstream API) override
        this to yield tokens as they arrive.
        """
        text = self.generate(messages, temperature=temperature, max_tokens=max_tokens)
        yield from _chunk_text(text)


def _chunk_text(text: str, *, pieces_per_chunk: int = 4) -> Iterator[str]:
    """Split ``text`` into small reassemblable pieces (word + trailing space)."""
    pieces = re.findall(r"\S+\s*", text)
    if "".join(pieces) != text:
        # Exotic whitespace the regex split cannot reproduce; stream as one piece.
        pieces = [text] if text else []
    for index in range(0, len(pieces), pieces_per_chunk):
        yield "".join(pieces[index : index + pieces_per_chunk])


def _check_texts(texts: Sequence[str]) -> None:
    if any(not text.strip() for text in texts):
        msg = "embedding input texts must be non-empty"
        raise ValueError(msg)


class FakeEmbeddingProvider(EmbeddingProvider):
    """Deterministic lexical embedding for local dev and tests.

    Each word token (plus each CJK character, counted individually) is hashed
    into one vector dimension with a signed contribution — a lexical variant
    of the hashing trick. Properties that make it a faithful test double:

    * same text → same vector, always (across processes and platforms);
    * texts sharing words get genuinely similar vectors (cosine > 0), so
      retrieval/rerank plumbing can be verified end-to-end;
    * texts with disjoint vocabularies are orthogonal (cosine = 0), which
      keeps ranking tests unambiguous;
    * vectors are L2-normalised, so cosine similarity reduces to a dot product.

    This is a test double, not a semantic model: it matches words, not
    meaning. Production swaps in a real adapter behind ``EmbeddingProvider``
    and re-embeds (``embedding_model`` on each chunk records which model
    produced the stored vector).
    """

    model = "fake-embedding-v1"

    def __init__(self, *, dimension: int = 256) -> None:
        if dimension < 2:
            msg = f"dimension must be >= 2, got {dimension}"
            raise ValueError(msg)
        self.dimension = dimension

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        _check_texts(texts)
        return [self._embed_one(text) for text in texts]

    def _embed_one(self, text: str) -> list[float]:
        lowered = text.lower()
        tokens = _TOKEN_RE.findall(lowered)
        tokens.extend(char for char in lowered if "一" <= char <= "鿿")
        if not tokens:
            tokens = [lowered]  # punctuation-only text still gets a stable vector
        vector = [0.0] * self.dimension
        for token in tokens:
            digest = hashlib.blake2b(token.encode("utf-8"), digest_size=8).digest()
            value = int.from_bytes(digest, "big")
            vector[value % self.dimension] += 1.0 if value & 1 else -1.0
        norm = math.sqrt(sum(component * component for component in vector))
        if norm == 0.0:
            # Token count is a multiple of the dimension and every collision
            # cancelled out; fall back to a single deterministic bucket.
            digest = hashlib.blake2b(lowered.encode("utf-8"), digest_size=8).digest()
            vector[int.from_bytes(digest, "big") % self.dimension] = 1.0
            norm = 1.0
        return [component / norm for component in vector]


class FakeRerankerProvider(RerankerProvider):
    """Deterministic lexical-overlap reranker.

    Score = fraction of the query's distinct word tokens that appear in the
    document. Good enough to test that S08/S09 actually re-order by score;
    a cross-encoder adapter replaces it in production.
    """

    model = "fake-reranker-v1"

    def rerank(self, query: str, documents: Sequence[str]) -> list[float]:
        query_terms = set(_TOKEN_RE.findall(query.lower()))
        if not query_terms:
            return [0.0 for _ in documents]
        scores = []
        for document in documents:
            doc_terms = set(_TOKEN_RE.findall(document.lower()))
            scores.append(len(query_terms & doc_terms) / len(query_terms))
        return scores


@dataclass
class FakeLLMProvider(LLMProvider):
    """Deterministic LLM stand-in: returns a configured (or hashed) reply.

    ``responses`` maps a prompt fingerprint — the lowercase, whitespace-
    collapsed user message — to a canned answer, so tests can script exact
    answers; unknown prompts get a stable echo derived from the input hash,
    which keeps runs reproducible without a network.
    """

    model: str = "fake-llm-v1"
    responses: dict[str, str] = field(default_factory=dict)

    def generate(
        self,
        messages: Sequence[ChatMessage],
        *,
        temperature: float = 0.0,
        max_tokens: int | None = None,
    ) -> str:
        user_text = next(
            (message.content for message in reversed(messages) if message.role == "user"),
            "",
        )
        fingerprint = " ".join(user_text.lower().split())
        if fingerprint in self.responses:
            return self.responses[fingerprint]
        digest = hashlib.blake2b(fingerprint.encode("utf-8"), digest_size=4).hexdigest()
        return f"[fake-llm:{self.model}] echo {digest}: {user_text[:200]}"


def build_embedding_provider(settings: Settings) -> EmbeddingProvider:
    """Resolve the configured embedding provider.

    Only the deterministic fake exists for now; production adapters register
    here under their provider name (e.g. "openai", "cohere") and this
    factory is the single place that mapping lives.
    """
    if settings.embedding_provider == "fake":
        return FakeEmbeddingProvider(dimension=settings.embedding_dimension)
    msg = (
        f"unknown embedding provider {settings.embedding_provider!r}; "
        "available: 'fake' (local dev). Production adapters register in "
        "askdocs.providers.build_embedding_provider."
    )
    raise ProviderError(msg)


def build_reranker_provider(settings: Settings) -> RerankerProvider:
    """Resolve the configured reranker (S08 re-scores fused candidates).

    Like ``build_embedding_provider``, this factory is the single place the
    provider name → implementation mapping lives; production registers
    cross-encoder HTTP adapters here.
    """
    if settings.rerank_provider == "fake":
        return FakeRerankerProvider()
    msg = (
        f"unknown rerank provider {settings.rerank_provider!r}; "
        "available: 'fake' (local dev). Production adapters register in "
        "askdocs.providers.build_reranker_provider."
    )
    raise ProviderError(msg)


def build_llm_provider(settings: Settings) -> LLMProvider:
    """Resolve the configured answer LLM (S09 streams over it).

    Same registration pattern as the other factories: production chat-model
    adapters (Anthropic, OpenAI, vLLM, …) are added here under their provider
    name; local dev runs the deterministic fake.
    """
    if settings.llm_provider == "fake":
        return FakeLLMProvider()
    msg = (
        f"unknown llm provider {settings.llm_provider!r}; "
        "available: 'fake' (local dev). Production adapters register in "
        "askdocs.providers.build_llm_provider."
    )
    raise ProviderError(msg)
