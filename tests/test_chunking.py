"""Chunking tests: section boundaries, size/overlap behaviour, metadata."""

import itertools

import pytest

from askdocs.chunking import ChunkingConfig, chunk_document, estimate_tokens
from askdocs.parsing import ParsedBlock, ParsedDocument


def _doc(*blocks: ParsedBlock, fmt: str = "markdown") -> ParsedDocument:
    return ParsedDocument(format=fmt, blocks=blocks)


class TestConfig:
    def test_overlap_must_be_smaller_than_chunk_size(self) -> None:
        with pytest.raises(ValueError, match="overlap"):
            ChunkingConfig(chunk_size=100, overlap=100)

    def test_sizes_must_be_sane(self) -> None:
        with pytest.raises(ValueError, match="chunk_size"):
            ChunkingConfig(chunk_size=0, overlap=0)
        with pytest.raises(ValueError, match="overlap"):
            ChunkingConfig(chunk_size=100, overlap=-1)


class TestSections:
    def test_chunks_never_cross_heading_boundaries(self) -> None:
        parsed = _doc(
            ParsedBlock("alpha one", ("A",)),
            ParsedBlock("alpha two", ("A",)),
            ParsedBlock("beta one", ("B",)),
        )
        chunks = chunk_document(parsed, ChunkingConfig(chunk_size=500, overlap=50))

        assert len(chunks) == 2
        assert "alpha one" in chunks[0].text and "alpha two" in chunks[0].text
        assert "beta" not in chunks[0].text
        assert chunks[1].text == "beta one"

    def test_same_heading_after_an_interruption_is_a_new_section(self) -> None:
        parsed = _doc(
            ParsedBlock("first A block", ("A",)),
            ParsedBlock("B block", ("B",)),
            ParsedBlock("second A block", ("A",)),
        )
        chunks = chunk_document(parsed, ChunkingConfig(chunk_size=500, overlap=50))

        assert [c.text for c in chunks] == ["first A block", "B block", "second A block"]


class TestPackingAndOverlap:
    def test_paragraphs_pack_up_to_chunk_size(self) -> None:
        parsed = _doc(
            ParsedBlock("x" * 40, ("S",)),
            ParsedBlock("y" * 40, ("S",)),
            ParsedBlock("z" * 40, ("S",)),
        )
        chunks = chunk_document(parsed, ChunkingConfig(chunk_size=90, overlap=0))

        assert [c.text for c in chunks] == ["x" * 40 + "\n\n" + "y" * 40, "z" * 40]

    def test_consecutive_chunks_share_overlap_context(self) -> None:
        paragraphs = [f"paragraph {i} " + "w" * 30 for i in range(6)]
        parsed = _doc(*(ParsedBlock(p, ("S",)) for p in paragraphs))
        config = ChunkingConfig(chunk_size=120, overlap=30)
        chunks = chunk_document(parsed, config)

        assert len(chunks) > 1
        for previous, current in itertools.pairwise(chunks):
            # Some tail of the previous chunk reappears at the head of the next.
            tail_words = previous.text.split()[-2:]
            assert any(word in current.text for word in tail_words), (
                f"no overlap between {previous.text!r} and {current.text!r}"
            )

    def test_overlap_never_pushes_a_chunk_past_chunk_size(self) -> None:
        # Worst case: nearly-full blocks back to back with a large overlap.
        parsed = _doc(*(ParsedBlock(str(i) * 79, ("S",)) for i in range(8)))
        config = ChunkingConfig(chunk_size=80, overlap=79)
        chunks = chunk_document(parsed, config)

        assert all(len(c.text) <= config.chunk_size for c in chunks)

    def test_oversized_paragraph_is_split_with_sliding_windows(self) -> None:
        text = "".join(f"{i:04d}" for i in range(75))  # 300 chars, no spaces
        parsed = _doc(ParsedBlock(text, ("S",)))
        chunks = chunk_document(parsed, ChunkingConfig(chunk_size=100, overlap=20))

        assert len(chunks) == 4  # step 80: offsets 0, 80, 160, 240
        assert all(len(c.text) <= 100 for c in chunks)
        # Sliding windows overlap: chars 80..99 appear in both chunk 0 and 1.
        assert chunks[0].text[80:] == chunks[1].text[:20]
        # Dropping each window's overlap prefix reconstructs the original.
        assert chunks[0].text + "".join(c.text[20:] for c in chunks[1:]) == text

    def test_every_paragraph_survives_chunking(self) -> None:
        paragraphs = [f"unique-marker-{i} " + "filler " * 10 for i in range(10)]
        parsed = _doc(*(ParsedBlock(p.strip(), ("S",)) for p in paragraphs))
        chunks = chunk_document(parsed, ChunkingConfig(chunk_size=150, overlap=30))

        joined = "\n".join(c.text for c in chunks)
        for i in range(10):
            assert f"unique-marker-{i}" in joined


class TestMetadata:
    def test_heading_and_format_are_recorded(self) -> None:
        parsed = _doc(ParsedBlock("body", ("Guide", "Install")))
        (chunk,) = chunk_document(parsed, ChunkingConfig())

        assert chunk.metadata["format"] == "markdown"
        assert chunk.metadata["heading_path"] == ["Guide", "Install"]
        assert chunk.metadata["heading"] == "Install"
        assert chunk.metadata["char_count"] == len("body")

    def test_page_range_spans_the_blocks_in_the_chunk(self) -> None:
        parsed = _doc(
            ParsedBlock("page one text", (), page=1),
            ParsedBlock("page two text", (), page=2),
            fmt="pdf",
        )
        (chunk,) = chunk_document(parsed, ChunkingConfig(chunk_size=500, overlap=0))

        assert chunk.metadata["page_start"] == 1
        assert chunk.metadata["page_end"] == 2

    def test_preamble_blocks_have_no_heading(self) -> None:
        parsed = _doc(ParsedBlock("before any heading", ()))
        (chunk,) = chunk_document(parsed, ChunkingConfig())

        assert chunk.metadata["heading"] is None
        assert chunk.metadata["heading_path"] == []

    def test_token_count_is_estimated_for_every_chunk(self) -> None:
        parsed = _doc(ParsedBlock("some english text", ("S",)))
        (chunk,) = chunk_document(parsed, ChunkingConfig())
        assert chunk.token_count == estimate_tokens("some english text") >= 1

    def test_estimate_tokens_counts_cjk_per_character(self) -> None:
        assert estimate_tokens("知识库问答") == 5
        assert estimate_tokens("abcdefgh") == 2
        assert estimate_tokens("") == 1
