"""Parser tests: the three formats, metadata retention, diagnosable failures."""

import pytest

from askdocs.parsing import DocumentParseError, parse_document
from fixtures_docs import (
    CORRUPT_DOCX_BYTES,
    CORRUPT_PDF_BYTES,
    SAMPLE_MARKDOWN,
    docx_bytes,
    markdown_bytes,
    pdf_bytes,
    scanned_pdf_bytes,
)


class TestMarkdown:
    def test_headings_and_paragraphs_become_blocks(self) -> None:
        parsed = parse_document(markdown_bytes(), "guide.md")

        assert parsed.format == "markdown"
        texts = [block.text for block in parsed.blocks]
        assert "Welcome to the handbook. It explains how the team works." in texts
        assert any(text.startswith("```bash") for text in texts)

    def test_heading_hierarchy_is_preserved(self) -> None:
        parsed = parse_document(markdown_bytes(), "guide.md")

        access = next(b for b in parsed.blocks if b.text.startswith("Request VPN"))
        assert access.heading_path == ("Engineering Handbook", "Onboarding", "Getting access")
        deploys = next(b for b in parsed.blocks if b.text.startswith("We deploy"))
        assert deploys.heading_path == ("Engineering Handbook", "Deployments")

    def test_heading_inside_code_fence_is_not_a_heading(self) -> None:
        parsed = parse_document(markdown_bytes(), "guide.md")

        fence = next(b for b in parsed.blocks if b.text.startswith("```bash"))
        assert "# this comment is not a heading" in fence.text
        assert fence.heading_path == ("Engineering Handbook", "Deployments")

    def test_sibling_headings_replace_each_other_in_the_path(self) -> None:
        text = "# Top\n\n## First\n\nalpha\n\n## Second\n\nbeta\n"
        parsed = parse_document(text.encode(), "doc.md")

        beta = next(b for b in parsed.blocks if b.text == "beta")
        assert beta.heading_path == ("Top", "Second")

    def test_markdown_blocks_have_no_page(self) -> None:
        parsed = parse_document(markdown_bytes(), "guide.md")
        assert all(block.page is None for block in parsed.blocks)

    def test_bom_does_not_corrupt_the_first_heading(self) -> None:
        parsed = parse_document(b"\xef\xbb\xbf# Title\n\nBody text.\n", "bom.md")
        body = next(b for b in parsed.blocks if b.text == "Body text.")
        assert body.heading_path == ("Title",)

    def test_empty_markdown_fails_with_a_diagnosable_error(self) -> None:
        with pytest.raises(DocumentParseError, match="no text content"):
            parse_document(b"# Only a heading\n", "empty.md")

    def test_non_utf8_markdown_fails_with_a_diagnosable_error(self) -> None:
        with pytest.raises(DocumentParseError, match="not valid UTF-8"):
            parse_document(b"\xff\xfe invalid \x80", "binary.md")


class TestPdf:
    def test_pages_become_blocks_with_page_numbers(self) -> None:
        data = pdf_bytes(["First page content.", "Second page content."])
        parsed = parse_document(data, "report.pdf")

        assert parsed.format == "pdf"
        assert parsed.page_count == 2
        by_page = {block.page: block.text for block in parsed.blocks}
        assert "First page content." in by_page[1]
        assert "Second page content." in by_page[2]

    def test_wrapped_lines_are_rejoined_into_sentences(self) -> None:
        long_line = "word " * 60  # far wider than the page, forces wrapping
        parsed = parse_document(pdf_bytes([long_line.strip()]), "wrap.pdf")

        assert len(parsed.blocks) == 1
        assert "word word word" in parsed.blocks[0].text
        assert "\n" not in parsed.blocks[0].text

    def test_scanned_pdf_fails_mentioning_ocr(self) -> None:
        with pytest.raises(DocumentParseError, match=r"scanned|OCR"):
            parse_document(scanned_pdf_bytes(), "scan.pdf")

    def test_corrupt_pdf_fails_with_a_diagnosable_error(self) -> None:
        with pytest.raises(DocumentParseError, match="PDF"):
            parse_document(CORRUPT_PDF_BYTES, "broken.pdf")


class TestDocx:
    def test_headings_paragraphs_and_tables_become_blocks(self) -> None:
        parsed = parse_document(docx_bytes(), "guide.docx")

        assert parsed.format == "docx"
        texts = [block.text for block in parsed.blocks]
        assert "Submit receipts within 30 days." in texts
        table = next(b for b in parsed.blocks if "Meals | 60" in b.text)
        assert "Category | Limit" in table.text

    def test_heading_hierarchy_is_preserved(self) -> None:
        parsed = parse_document(docx_bytes(), "guide.docx")

        per_diem = next(b for b in parsed.blocks if b.text.startswith("Meals are reimbursed"))
        assert per_diem.heading_path == ("Employee Guide", "Expenses", "Per diem")
        table = next(b for b in parsed.blocks if "Meals | 60" in b.text)
        assert table.heading_path == ("Employee Guide", "Expenses", "Per diem")

    def test_docx_blocks_have_no_page(self) -> None:
        parsed = parse_document(docx_bytes(), "guide.docx")
        assert all(block.page is None for block in parsed.blocks)

    def test_empty_docx_fails_with_a_diagnosable_error(self) -> None:
        with pytest.raises(DocumentParseError, match="no text content"):
            parse_document(docx_bytes([("h1", "Lonely heading")]), "empty.docx")

    def test_corrupt_docx_fails_with_a_diagnosable_error(self) -> None:
        with pytest.raises(DocumentParseError, match="DOCX"):
            parse_document(CORRUPT_DOCX_BYTES, "broken.docx")

    def test_not_a_zip_at_all_fails_with_a_diagnosable_error(self) -> None:
        with pytest.raises(DocumentParseError, match="DOCX"):
            parse_document(b"plain text pretending", "fake.docx")


class TestDispatch:
    def test_unknown_extension_is_rejected(self) -> None:
        with pytest.raises(DocumentParseError, match="unsupported"):
            parse_document(b"data", "notes.txt")

    def test_markdown_sample_fixture_is_reusable(self) -> None:
        # The shared fixture parses cleanly — guards every test that builds on it.
        parsed = parse_document(SAMPLE_MARKDOWN.encode(), "sample.md")
        assert len(parsed.blocks) >= 5
