"""arXiv lookup through the public arXiv API (Atom XML).

`fetch_arxiv("2401.12345")` returns the title, authors, date and abstract as text.
With full_text=True the paper's PDF text is appended after the abstract.
"""
import re
import xml.etree.ElementTree as ET

import httpx

from app.config import settings

from .fetch import FetchError, _headers
from .pdf import read_pdf

API_URL = "https://export.arxiv.org/api/query"
_ATOM = {"a": "http://www.w3.org/2005/Atom"}
# new style 2401.12345 / 2401.12345v2, old style hep-th/9901001
_ARXIV_ID = re.compile(r"(\d{4}\.\d{4,5}(?:v\d+)?|[a-z\-]+(?:\.[A-Za-z]{2})?/\d{7}(?:v\d+)?)", re.IGNORECASE)


def parse_arxiv_id(identifier: str) -> str:
    """Accept an id, an abs/pdf URL or 'arXiv:...' and return the bare id."""
    text = identifier.strip()
    text = re.sub(r"^arxiv:", "", text, flags=re.IGNORECASE)
    text = re.sub(r"\.pdf$", "", text)
    match = _ARXIV_ID.search(text)
    if not match:
        raise FetchError(f"Not a valid arXiv id or URL: {identifier!r}")
    return match.group(1)


def _text(entry: ET.Element, tag: str) -> str:
    node = entry.find(f"a:{tag}", _ATOM)
    return " ".join((node.text or "").split()) if node is not None else ""


def parse_arxiv_feed(xml_text: str) -> dict:
    """Pull title, authors, published date and abstract out of an arXiv API response."""
    try:
        root = ET.fromstring(xml_text)
    except ET.ParseError as exc:
        raise FetchError(f"arXiv returned invalid XML: {exc}") from exc
    entry = root.find("a:entry", _ATOM)
    if entry is None:
        raise FetchError("arXiv has no paper with that id")
    title = _text(entry, "title")
    if title.lower() == "error":  # the API reports bad ids as an entry titled "Error"
        raise FetchError(f"arXiv error: {_text(entry, 'summary')}")
    authors = [_text(a, "name") for a in entry.findall("a:author", _ATOM)]
    return {
        "title": title,
        "authors": [a for a in authors if a],
        "published": _text(entry, "published")[:10],
        "abstract": _text(entry, "summary"),
    }


def fetch_arxiv(identifier: str, full_text: bool = False) -> str:
    """Metadata + abstract for one arXiv paper, optionally followed by the PDF text."""
    arxiv_id = parse_arxiv_id(identifier)
    try:
        with httpx.Client(timeout=settings.fetch_timeout, follow_redirects=True, headers=_headers()) as client:
            resp = client.get(API_URL, params={"id_list": arxiv_id})
            resp.raise_for_status()
    except (httpx.HTTPError, httpx.InvalidURL) as exc:
        raise FetchError(f"Could not reach arXiv for {arxiv_id}: {exc}") from exc

    paper = parse_arxiv_feed(resp.text)
    out = (
        f"{paper['title']}\n"
        f"Authors: {', '.join(paper['authors'])}\n"
        f"Published: {paper['published']}\n"
        f"arXiv: https://arxiv.org/abs/{arxiv_id}\n\n"
        f"Abstract:\n{paper['abstract']}"
    )
    if full_text:
        try:
            out += "\n\nFull text:\n" + read_pdf(f"https://arxiv.org/pdf/{arxiv_id}")
        except FetchError:
            pass  # the abstract alone is still a usable source
    return out[: settings.max_page_chars]
