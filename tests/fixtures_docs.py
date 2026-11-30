"""Programmatic test fixtures for the three supported document formats.

Fixtures are generated in code (never committed as binaries) so every test
document is reviewable, deterministic, and cheap to vary — a test that needs
a longer paragraph or an extra heading builds one inline.

Each builder returns raw bytes, exactly what an upload would store.
"""

import io

import docx
from fpdf import FPDF

# --------------------------------------------------------------------------
# Markdown
# --------------------------------------------------------------------------

SAMPLE_MARKDOWN = """\
# Engineering Handbook

Welcome to the handbook. It explains how the team works.

## Onboarding

New engineers pair with a buddy for the first two weeks.

### Getting access

Request VPN and repository access on your first day.

## Deployments

We deploy every weekday morning. Fridays are reserved for hotfixes.

```bash
# this comment is not a heading
make deploy
```
"""


def markdown_bytes(text: str = SAMPLE_MARKDOWN) -> bytes:
    return text.encode("utf-8")


# --------------------------------------------------------------------------
# PDF
# --------------------------------------------------------------------------


def pdf_bytes(pages: list[str]) -> bytes:
    """A text PDF with one page per entry (lines split on newlines)."""
    pdf = FPDF()
    for page_text in pages:
        pdf.add_page()
        pdf.set_font("helvetica", size=12)
        for line in page_text.splitlines():
            # multi_cell wraps long lines; an explicit small height keeps
            # line spacing predictable.
            pdf.multi_cell(0, 8, line if line else " ")
    return bytes(pdf.output())


def scanned_pdf_bytes() -> bytes:
    """A valid PDF with a page but no text layer, like a scanner output."""
    pdf = FPDF()
    pdf.add_page()
    return bytes(pdf.output())


CORRUPT_PDF_BYTES = b"%PDF-1.7\nthis is not a real pdf body, the xref is garbage" + b"\x00" * 64


# --------------------------------------------------------------------------
# DOCX
# --------------------------------------------------------------------------


def docx_bytes(
    blocks: list[tuple[str, str]] | None = None,
) -> bytes:
    """A DOCX built from (kind, text) pairs.

    Kinds: "title", "h1".."h3", "p", and "table" (text is rows separated by
    newlines, cells by ``|``).
    """
    if blocks is None:
        blocks = [
            ("title", "Employee Guide"),
            ("p", "This guide covers expenses and travel."),
            ("h1", "Expenses"),
            ("p", "Submit receipts within 30 days."),
            ("h2", "Per diem"),
            ("p", "Meals are reimbursed up to 60 per day."),
            ("table", "Category | Limit\nMeals | 60\nHotel | 200"),
        ]
    document = docx.Document()
    for kind, text in blocks:
        if kind == "title":
            document.add_heading(text, level=0)
        elif kind.startswith("h"):
            document.add_heading(text, level=int(kind[1]))
        elif kind == "p":
            document.add_paragraph(text)
        elif kind == "table":
            rows = [row.split("|") for row in text.splitlines()]
            table = document.add_table(rows=len(rows), cols=len(rows[0]))
            for row_idx, row in enumerate(rows):
                for col_idx, cell in enumerate(row):
                    table.rows[row_idx].cells[col_idx].text = cell.strip()
        else:
            msg = f"unknown docx fixture block kind: {kind}"
            raise ValueError(msg)
    buffer = io.BytesIO()
    document.save(buffer)
    return buffer.getvalue()


CORRUPT_DOCX_BYTES = b"PK\x03\x04" + b"\xff" * 128  # zip magic, then garbage
