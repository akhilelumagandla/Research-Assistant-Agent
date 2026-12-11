"""PDF reading: download a PDF and extract its text with pypdf.

Same pattern as fetch.py: libraries stay behind one small function, and every
failure becomes a FetchError so callers only need to handle one exception type.
Scanned PDFs (images without a text layer) have nothing to extract and raise FetchError.
"""
import io

import httpx
from pypdf import PdfReader
from pypdf.errors import PyPdfError

from app.config import settings

from .fetch import FetchError, _headers


def _download(url: str) -> bytes:
    """Download a PDF, refusing anything larger than settings.max_pdf_bytes."""
    chunks, size = [], 0
    try:
        with httpx.Client(timeout=settings.fetch_timeout * 3, follow_redirects=True, headers=_headers()) as client:
            with client.stream("GET", url) as resp:
                resp.raise_for_status()
                for chunk in resp.iter_bytes():
                    size += len(chunk)
                    if size > settings.max_pdf_bytes:
                        raise FetchError(f"PDF at {url} is larger than {settings.max_pdf_bytes} bytes")
                    chunks.append(chunk)
    except (httpx.HTTPError, httpx.InvalidURL) as exc:
        raise FetchError(f"Could not download {url}: {exc}") from exc
    return b"".join(chunks)


def extract_pdf_text(data: bytes) -> str:
    """Text of the first settings.max_pdf_pages pages, joined with newlines."""
    if not data.lstrip()[:5] == b"%PDF-":
        raise FetchError("The downloaded file is not a PDF")
    try:
        reader = PdfReader(io.BytesIO(data))
        if reader.is_encrypted and not reader.decrypt(""):
            raise FetchError("The PDF is password protected")
        pages = []
        for page in reader.pages[: settings.max_pdf_pages]:
            try:
                pages.append(page.extract_text() or "")
            except Exception:  # one broken page should not lose the whole document
                continue
    except PyPdfError as exc:
        raise FetchError(f"Could not parse the PDF: {exc}") from exc
    return "\n".join(p.strip() for p in pages if p.strip())


def read_pdf(url: str) -> str:
    """Download a PDF and return its text (capped at settings.max_page_chars)."""
    text = extract_pdf_text(_download(url))
    if len(text) < settings.min_page_chars:
        raise FetchError(f"No readable text in {url} (a scanned PDF?)")
    return text[: settings.max_page_chars]
