"""Structure-aware chunking: parsed blocks → retrieval-sized chunks.

Chunking never crosses a heading boundary: every chunk belongs to exactly one
``heading_path``, so citations (S09) can always name the section a chunk came
from. Within a section, consecutive paragraphs are packed into chunks up to
``chunk_size`` characters; consecutive chunks share ``overlap`` characters of
tail/head context so a sentence split across a boundary is still retrievable
from either side. A single paragraph larger than ``chunk_size`` is cut with a
sliding window (same overlap).

Sizes are in characters, not tokens: local dev has no tokenizer dependency
and character budgets are deterministic across platforms. ``estimate_tokens``
provides the approximate ``token_count`` stored on each chunk (a real
tokenizer can replace it when S07 brings embedding models); the heuristic
counts CJK characters as ~1 token each and other text at ~4 characters per
token.
"""

from collections.abc import Iterator
from dataclasses import dataclass

from askdocs.parsing import ParsedBlock, ParsedDocument
from askdocs.repositories.knowledge import ChunkInput

_PARAGRAPH_JOIN = "\n\n"


@dataclass(frozen=True)
class ChunkingConfig:
    chunk_size: int = 1200
    overlap: int = 200

    def __post_init__(self) -> None:
        if self.chunk_size <= 0:
            msg = f"chunk_size must be positive, got {self.chunk_size}"
            raise ValueError(msg)
        if not 0 <= self.overlap < self.chunk_size:
            msg = (
                f"overlap must be >= 0 and smaller than chunk_size, "
                f"got overlap={self.overlap}, chunk_size={self.chunk_size}"
            )
            raise ValueError(msg)


def estimate_tokens(text: str) -> int:
    """Cheap deterministic token estimate (see module docstring)."""
    cjk = sum(1 for char in text if "一" <= char <= "鿿")
    other = len(text) - cjk
    return max(1, cjk + other // 4)


def chunk_document(parsed: ParsedDocument, config: ChunkingConfig) -> list[ChunkInput]:
    chunks: list[ChunkInput] = []
    for section in _sections(parsed.blocks):
        chunks.extend(_chunk_section(section, parsed.format, config))
    return chunks


def _sections(blocks: tuple[ParsedBlock, ...]) -> Iterator[list[ParsedBlock]]:
    """Group consecutive blocks sharing one heading path."""
    section: list[ParsedBlock] = []
    for block in blocks:
        if section and block.heading_path != section[0].heading_path:
            yield section
            section = []
        section.append(block)
    if section:
        yield section


def _chunk_section(
    blocks: list[ParsedBlock], fmt: str, config: ChunkingConfig
) -> list[ChunkInput]:
    heading_path = blocks[0].heading_path
    chunks: list[ChunkInput] = []
    buffer = ""
    pages: list[int] = []

    def close_buffer() -> None:
        nonlocal buffer, pages
        text = buffer.strip()
        chunk_pages, buffer, pages = pages, "", []
        if text:
            chunks.append(_make_chunk(text, heading_path, chunk_pages, fmt))

    for block in blocks:
        if len(block.text) > config.chunk_size:
            close_buffer()
            for window in _sliding_windows(block.text, config):
                chunks.append(
                    _make_chunk(
                        window,
                        block.heading_path,
                        [block.page] if block.page is not None else [],
                        fmt,
                    )
                )
            continue

        candidate = f"{buffer}{_PARAGRAPH_JOIN}{block.text}" if buffer else block.text
        if buffer and len(candidate) > config.chunk_size:
            # Clamp the carried context so the seeded buffer (tail + join +
            # block) still fits within chunk_size.
            tail_budget = min(
                config.overlap, config.chunk_size - len(block.text) - len(_PARAGRAPH_JOIN)
            )
            tail = _overlap_tail(buffer, tail_budget)
            close_buffer()
            buffer = f"{tail}{_PARAGRAPH_JOIN}{block.text}" if tail else block.text
        else:
            buffer = candidate
        if block.page is not None and block.page not in pages:
            pages.append(block.page)

    close_buffer()
    return chunks


def _sliding_windows(text: str, config: ChunkingConfig) -> Iterator[str]:
    step = config.chunk_size - config.overlap
    start = 0
    while True:
        yield text[start : start + config.chunk_size]
        if start + config.chunk_size >= len(text):
            return
        start += step


def _overlap_tail(text: str, overlap: int) -> str:
    """The trailing context carried into the next chunk.

    Cut at a space when one exists in the window so the carried text starts
    on a word boundary; CJK text simply cuts at the character offset.
    """
    if overlap <= 0:
        return ""
    tail = text[-overlap:]
    space = tail.find(" ")
    if 0 < space < len(tail) - 1:
        tail = tail[space + 1 :]
    return tail.strip()


def _make_chunk(
    text: str, heading_path: tuple[str, ...], pages: list[int], fmt: str
) -> ChunkInput:
    return ChunkInput(
        text=text,
        token_count=estimate_tokens(text),
        metadata={
            "format": fmt,
            "heading_path": list(heading_path),
            "heading": heading_path[-1] if heading_path else None,
            "page_start": min(pages) if pages else None,
            "page_end": max(pages) if pages else None,
            "char_count": len(text),
        },
    )
