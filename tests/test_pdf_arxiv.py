"""PDF and arXiv tools: parsing logic only, no network."""
import pytest

from app.tools import arxiv, pdf
from app.tools.fetch import FetchError


def make_pdf(text: str) -> bytes:
    """A tiny valid one-page PDF containing `text` (used instead of a binary fixture)."""
    stream = f"BT /F1 12 Tf 72 720 Td ({text}) Tj ET".encode()
    objs = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R "
        b"/Resources << /Font << /F1 5 0 R >> >> >>",
        b"<< /Length %d >>\nstream\n" % len(stream) + stream + b"\nendstream",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    ]
    out, offsets = b"%PDF-1.4\n", []
    for i, obj in enumerate(objs, 1):
        offsets.append(len(out))
        out += b"%d 0 obj\n" % i + obj + b"\nendobj\n"
    xref_at = len(out)
    out += b"xref\n0 %d\n0000000000 65535 f \n" % (len(objs) + 1)
    for off in offsets:
        out += b"%010d 00000 n \n" % off
    out += b"trailer\n<< /Size %d /Root 1 0 R >>\nstartxref\n%d\n%%%%EOF\n" % (len(objs) + 1, xref_at)
    return out


LONG_TEXT = "Gradient boosting builds trees one after another to fix earlier errors. " * 5


def test_extract_pdf_text_reads_the_text_layer():
    assert "Gradient boosting builds trees" in pdf.extract_pdf_text(make_pdf(LONG_TEXT))


def test_extract_pdf_text_rejects_non_pdf_bytes():
    with pytest.raises(FetchError):
        pdf.extract_pdf_text(b"<html>not a pdf</html>")


def test_read_pdf_returns_text_and_respects_the_char_cap(monkeypatch):
    monkeypatch.setattr(pdf, "_download", lambda url: make_pdf(LONG_TEXT))
    monkeypatch.setattr(pdf.settings, "max_page_chars", 100)
    assert len(pdf.read_pdf("https://example.com/a.pdf")) == 100


def test_read_pdf_rejects_pdfs_without_readable_text(monkeypatch):
    monkeypatch.setattr(pdf, "_download", lambda url: make_pdf("hi"))
    with pytest.raises(FetchError):
        pdf.read_pdf("https://example.com/scan.pdf")


@pytest.mark.parametrize(
    "given, expected",
    [
        ("2401.12345", "2401.12345"),
        ("arXiv:2401.12345v2", "2401.12345v2"),
        ("https://arxiv.org/abs/1706.03762", "1706.03762"),
        ("https://arxiv.org/pdf/1706.03762.pdf", "1706.03762"),
        ("https://arxiv.org/abs/hep-th/9901001", "hep-th/9901001"),
    ],
)
def test_parse_arxiv_id(given, expected):
    assert arxiv.parse_arxiv_id(given) == expected


def test_parse_arxiv_id_rejects_garbage():
    with pytest.raises(FetchError):
        arxiv.parse_arxiv_id("not an id")


FEED = """<?xml version="1.0" encoding="UTF-8"?>
<feed xmlns="http://www.w3.org/2005/Atom">
  <entry>
    <title>Attention Is
      All You Need</title>
    <summary>  The dominant sequence transduction models   are based on recurrent networks. </summary>
    <published>2017-06-12T17:57:34Z</published>
    <author><name>Ashish Vaswani</name></author>
    <author><name>Noam Shazeer</name></author>
  </entry>
</feed>"""


def test_parse_arxiv_feed_extracts_and_cleans_fields():
    paper = arxiv.parse_arxiv_feed(FEED)
    assert paper["title"] == "Attention Is All You Need"
    assert paper["authors"] == ["Ashish Vaswani", "Noam Shazeer"]
    assert paper["published"] == "2017-06-12"
    assert paper["abstract"].startswith("The dominant sequence")


def test_parse_arxiv_feed_reports_missing_and_error_entries():
    empty = '<feed xmlns="http://www.w3.org/2005/Atom"></feed>'
    with pytest.raises(FetchError):
        arxiv.parse_arxiv_feed(empty)
    error = '<feed xmlns="http://www.w3.org/2005/Atom"><entry><title>Error</title><summary>bad id</summary></entry></feed>'
    with pytest.raises(FetchError, match="bad id"):
        arxiv.parse_arxiv_feed(error)
