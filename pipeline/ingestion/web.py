"""Web / HTML helpers: fetch URLs and extract the main content as Markdown."""

from dataclasses import dataclass
from typing import Optional, Tuple
from urllib.parse import urlparse
import logging
import re

import requests
import trafilatura
from bs4 import BeautifulSoup

from config import settings
from pipeline.ingestion.formats import MIME_EXTENSIONS

logger = logging.getLogger(__name__)

USER_AGENT = "Mozilla/5.0 (compatible; LocalRAGBot/1.0; +https://example.invalid/bot)"
MIN_MAIN_CONTENT_CHARS = 200


@dataclass
class FetchedResource:
    url: str
    content: bytes
    content_type: str
    status_code: int

    @property
    def is_html(self) -> bool:
        return "html" in self.content_type or (not self.content_type and self.content.lstrip()[:1] == b"<")

    @property
    def file_extension(self) -> Optional[str]:
        """Extension for downloadable documents (PDF, DOCX, ...), None for HTML."""
        if self.is_html:
            return None
        return MIME_EXTENSIONS.get(self.content_type)

    def text(self) -> str:
        match = re.search(r"charset=([\w-]+)", self.content_type or "")
        encoding = match.group(1) if match else None
        if not encoding:
            head = self.content[:2048].decode("ascii", errors="ignore")
            meta = re.search(r"<meta[^>]+charset=[\"']?([\w-]+)", head, flags=re.IGNORECASE)
            encoding = meta.group(1) if meta else "utf-8"
        try:
            return self.content.decode(encoding, errors="replace")
        except LookupError:
            return self.content.decode("utf-8", errors="replace")


def validate_url(url: str) -> str:
    parsed = urlparse(url.strip())
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        raise ValueError(f"Invalid URL (only http/https are supported): {url}")
    return url.strip()


def fetch_url(url: str) -> FetchedResource:
    """Download a URL with a timeout and a size cap."""
    url = validate_url(url)
    max_bytes = settings.URL_MAX_MB * 1024 * 1024
    with requests.get(
        url,
        headers={"User-Agent": USER_AGENT, "Accept": "text/html,application/xhtml+xml,application/pdf,*/*;q=0.8"},
        timeout=settings.URL_FETCH_TIMEOUT_S,
        stream=True,
        allow_redirects=True,
    ) as response:
        response.raise_for_status()
        chunks, size = [], 0
        for chunk in response.iter_content(chunk_size=65536):
            size += len(chunk)
            if size > max_bytes:
                raise ValueError(f"URL content exceeds URL_MAX_MB={settings.URL_MAX_MB}")
            chunks.append(chunk)
        content_type = (response.headers.get("Content-Type") or "").split(";")[0].strip().lower()
        full_type = response.headers.get("Content-Type") or ""
        return FetchedResource(
            url=response.url,
            content=b"".join(chunks),
            content_type=content_type if "charset" not in full_type else f"{content_type}; {full_type.split(';', 1)[1].strip()}",
            status_code=response.status_code,
        )


def html_title(html: str) -> str:
    try:
        meta = trafilatura.extract_metadata(html)
        if meta is not None and meta.title:
            return meta.title.strip()
    except Exception:
        pass
    soup = BeautifulSoup(html, "html.parser")
    return soup.title.get_text(strip=True) if soup.title else ""


def extract_main_content(html: str, url: Optional[str] = None) -> Tuple[Optional[str], str]:
    """Return (markdown or None, title).

    trafilatura strips navigation, footers, cookie banners and ads, and keeps
    headings, lists and tables. None means "too little main content found":
    the caller should fall back to converting the full HTML.
    """
    title = html_title(html)
    markdown = trafilatura.extract(
        html,
        url=url,
        output_format="markdown",
        include_tables=True,
        include_links=False,
        include_images=False,
        include_comments=False,
        favor_recall=True,
    )
    if not markdown or len(markdown.strip()) < MIN_MAIN_CONTENT_CHARS:
        return None, title
    if title and not markdown.lstrip().startswith("#"):
        markdown = f"# {title}\n\n{markdown}"
    return markdown, title
