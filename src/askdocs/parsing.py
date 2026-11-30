"""Document parsing: raw bytes → structured text blocks with metadata.

Each parser turns one uploaded file into a :class:`ParsedDocument` — an
ordered list of :class:`ParsedBlock` items, where every block knows which
heading section it belongs to (``heading_path``) and, for paginated formats,
which page it came from. Chunking (``askdocs.chunking``) consumes these
blocks; it never sees raw bytes.

Failure policy: anything that makes a document unusable for retrieval —
corrupt bytes, an encrypted PDF, a scanned PDF with no text layer, or a file
that parses to zero content — raises :class:`DocumentParseError` with a
message written for the end user (it is stored verbatim on
``Document.error_message``). The S05 worker treats these as permanent
failures: retrying a corrupt file can never succeed, so the job dead-letters
immediately and the retry endpoint is the user's explicit way back.

Markdown headings are ATX-style (``#`` … ``######``); setext headings
(``===``/``---`` underlines) are intentionally unsupported because ``---``
is ambiguous with thematic breaks and front matter. Headings inside fenced
code blocks are not treated as headings.
"""

import io
import re
import zipfile
from dataclasses import dataclass

import docx
import pypdf
from docx.table import Table
from docx.text.paragraph import Paragraph


class DocumentParseError(ValueError):
    """A document cannot be turned into retrievable text.

    The message is user-facing: it ends up in ``Document.error_message`` and
    in the dead-lettered job's error, so it must say *what* is wrong with the
    file, not just that parsing failed.
    """


@dataclass(frozen=True)
class ParsedBlock:
    """One structural unit of a document (a paragraph, a code fence, a table).

    ``heading_path`` is the chain of headings above the block, outermost
    first — e.g. ``("Guide", "Install", "Windows")``. ``page`` is the
    1-based page number for paginated formats (PDF), else None.
    """

    text: str
    heading_path: tuple[str, ...] = ()
    page: int | None = None


@dataclass(frozen=True)
class ParsedDocument:
    format: str  # "markdown" | "pdf" | "docx"
    blocks: tuple[ParsedBlock, ...]
    page_count: int | None = None


def parse_document(data: bytes, filename: str) -> ParsedDocument:
    """Dispatch on the filename extension (the upload whitelist guarantees it).

    Content is deliberately *not* sniffed here: a ``.pdf`` that is not a PDF
    is a parse failure with a clear message, not a silent format switch.
    """
    suffix = filename.rsplit(".", 1)[-1].lower() if "." in filename else ""
    if suffix == "md":
        return _parse_markdown_document(data)
    if suffix == "pdf":
        return _parse_pdf(data)
    if suffix == "docx":
        return _parse_docx(data)
    raise DocumentParseError(f"unsupported document extension: {filename!r}")


# --------------------------------------------------------------------------
# Markdown
# --------------------------------------------------------------------------

_ATX_HEADING = re.compile(r"^ {0,3}(#{1,6})[ \t]+(.*?)[ \t]*#*[ \t]*$")
_FENCE_OPEN = re.compile(r"^ {0,3}(```+|~~~+)")


def _parse_markdown_document(data: bytes) -> ParsedDocument:
    try:
        # utf-8-sig: a BOM must not glue itself onto the first heading.
        text = data.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise DocumentParseError(
            f"markdown file is not valid UTF-8 text ({exc.reason} at byte {exc.start})"
        ) from exc
    blocks = _parse_markdown(text)
    if not blocks:
        raise DocumentParseError("markdown file contains no text content")
    return ParsedDocument(format="markdown", blocks=tuple(blocks))


def _parse_markdown(text: str) -> list[ParsedBlock]:
    blocks: list[ParsedBlock] = []
    headings: list[tuple[int, str]] = []  # (level, title) stack, outermost first
    paragraph: list[str] = []
    fence: str | None = None  # opening marker (``` or ~~~) while inside a fence
    fence_lines: list[str] = []

    def heading_path() -> tuple[str, ...]:
        return tuple(title for _, title in headings)

    def flush_paragraph() -> None:
        if paragraph:
            blocks.append(ParsedBlock("\n".join(paragraph), heading_path()))
            paragraph.clear()

    for raw_line in text.splitlines():
        line = raw_line.rstrip()
        marker = _FENCE_OPEN.match(line)

        if fence is not None:
            fence_lines.append(line)
            # A closing fence uses the same character, at least as long, with
            # nothing else on the line.
            if (
                marker
                and marker.group(1)[0] == fence[0]
                and len(marker.group(1)) >= len(fence)
                and not line[len(marker.group(0)) :].strip()
            ):
                blocks.append(ParsedBlock("\n".join(fence_lines), heading_path()))
                fence, fence_lines = None, []
            continue

        if marker:
            flush_paragraph()
            fence = marker.group(1)
            fence_lines = [line]
            continue

        atx = _ATX_HEADING.match(line)
        if atx:
            flush_paragraph()
            level = len(atx.group(1))
            while headings and headings[-1][0] >= level:
                headings.pop()
            headings.append((level, atx.group(2).strip()))
            continue

        if not line.strip():
            flush_paragraph()
            continue
        paragraph.append(line)

    # An unclosed fence still contributes its content rather than vanishing.
    if fence is not None:
        blocks.append(ParsedBlock("\n".join(fence_lines), heading_path()))
    flush_paragraph()
    return blocks


# --------------------------------------------------------------------------
# PDF
# --------------------------------------------------------------------------


def _parse_pdf(data: bytes) -> ParsedDocument:
    try:
        reader = pypdf.PdfReader(io.BytesIO(data))
        # Empty-password decryption covers "owner-locked" files; anything
        # needing a real password is unrecoverable without user input.
        if reader.is_encrypted and not reader.decrypt(""):
            raise DocumentParseError("PDF is password-protected")
        pages_text = [(page.extract_text() or "") for page in reader.pages]
        page_count = len(reader.pages)
    except DocumentParseError:
        raise
    except Exception as exc:
        raise DocumentParseError(f"PDF is corrupted or unreadable ({exc})") from exc

    blocks: list[ParsedBlock] = []
    for page_number, page_text in enumerate(pages_text, start=1):
        for paragraph in re.split(r"\n\s*\n", page_text):
            # Extraction hard-wraps lines mid-sentence; rejoin them so
            # chunking and embedding see whole sentences.
            cleaned = " ".join(part.strip() for part in paragraph.splitlines() if part.strip())
            if cleaned:
                blocks.append(ParsedBlock(cleaned, page=page_number))

    if not blocks:
        raise DocumentParseError(
            "PDF contains no extractable text; it is likely a scanned document "
            "and OCR is not supported"
        )
    return ParsedDocument(format="pdf", blocks=tuple(blocks), page_count=page_count)


# --------------------------------------------------------------------------
# DOCX
# --------------------------------------------------------------------------

_HEADING_STYLE = re.compile(r"^heading (\d{1,2})$", re.IGNORECASE)


def _heading_level(style_name: str | None) -> int | None:
    if not style_name:
        return None
    # "Title" is the style ``add_heading(level=0)`` produces; it sits above
    # Heading 1, so it maps to level 0.
    if style_name.lower() == "title":
        return 0
    match = _HEADING_STYLE.match(style_name)
    return int(match.group(1)) if match else None


def _parse_docx(data: bytes) -> ParsedDocument:
    if not zipfile.is_zipfile(io.BytesIO(data)):
        raise DocumentParseError("DOCX is corrupted (not a valid Office Open XML package)")
    try:
        document = docx.Document(io.BytesIO(data))
    except Exception as exc:
        raise DocumentParseError(f"DOCX is corrupted or unreadable ({exc})") from exc

    blocks: list[ParsedBlock] = []
    headings: list[tuple[int, str]] = []

    def heading_path() -> tuple[str, ...]:
        return tuple(title for _, title in headings)

    # iter_inner_content yields paragraphs and tables in document order.
    for item in document.iter_inner_content():
        if isinstance(item, Table):
            rows = [
                " | ".join(cell.text.strip() for cell in row.cells)
                for row in item.rows
            ]
            text = "\n".join(row for row in rows if row.strip(" |"))
            if text:
                blocks.append(ParsedBlock(text, heading_path()))
            continue

        assert isinstance(item, Paragraph)
        text = item.text.strip()
        level = _heading_level(item.style.name if item.style is not None else None)
        if level is not None:
            if text:
                while headings and headings[-1][0] >= level:
                    headings.pop()
                headings.append((level, text))
            continue
        if text:
            blocks.append(ParsedBlock(text, heading_path()))

    if not blocks:
        raise DocumentParseError("DOCX contains no text content")
    return ParsedDocument(format="docx", blocks=tuple(blocks))


__all__ = [
    "DocumentParseError",
    "ParsedBlock",
    "ParsedDocument",
    "parse_document",
]
