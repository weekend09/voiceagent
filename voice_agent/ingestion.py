"""Document crawling, HTML-to-Markdown conversion, file parsing, and chunking."""

from __future__ import annotations

import hashlib
import html as html_lib
import json
import re
from collections import deque
from dataclasses import dataclass
from html.parser import HTMLParser
from typing import Any, Literal
from urllib.parse import urljoin, urlparse, urldefrag

import httpx
from firecrawl import FirecrawlApp

from voice_agent.config import CHUNK_OVERLAP, CHUNK_SIZE

_SKIP_EXTENSIONS = frozenset(
    {
        ".png",
        ".jpg",
        ".jpeg",
        ".gif",
        ".webp",
        ".svg",
        ".ico",
        ".pdf",
        ".zip",
        ".tar",
        ".gz",
        ".css",
        ".js",
        ".mjs",
        ".woff",
        ".woff2",
        ".ttf",
        ".mp3",
        ".mp4",
        ".wav",
    }
)


@dataclass(frozen=True)
class CrawledPage:
    """Normalized page or uploaded document ready for chunking and indexing."""

    url: str
    title: str
    content: str
    source_type: Literal["web", "file"] = "web"


def derive_source_id(origin: str) -> str:
    """Stable short identifier derived from a source URL or upload key."""
    return hashlib.md5(origin.strip().encode("utf-8")).hexdigest()[:12]


def derive_source_name(origin: str) -> str:
    """Human-readable label for a documentation URL or uploaded filename."""
    cleaned = origin.strip()
    if cleaned.startswith("upload://"):
        return cleaned.removeprefix("upload://")
    parsed = urlparse(cleaned)
    host = parsed.netloc or cleaned
    path = parsed.path.strip("/")
    if path:
        tail = path.split("/")[0]
        return f"{host}/{tail}"
    return host


def _get(obj: Any, *names: str, default: Any = None) -> Any:
    """Read a field from either a dict (firecrawl v1) or an object (firecrawl v2)."""
    for name in names:
        value = obj.get(name) if isinstance(obj, dict) else getattr(obj, name, None)
        if value:
            return value
    return default


def chunk_markdown(
    text: str,
    size: int = CHUNK_SIZE,
    overlap: int = CHUNK_OVERLAP,
) -> list[dict[str, Any]]:
    """Heading- and paragraph-aware markdown chunking with overlap.

    Tracks the active markdown heading hierarchy outside fenced code blocks so each
    chunk carries its ``section`` metadata for better citations and filtering.
    """
    if not text or not text.strip():
        return []

    heading_stack: list[tuple[int, str]] = []
    paragraphs: list[tuple[str, str]] = []
    in_fence = False
    fence_lines: list[str] = []
    current_section = ""

    raw_blocks = re.split(r"\n{2,}", text.replace("\r\n", "\n"))
    for block in raw_blocks:
        stripped = block.strip()
        if not stripped:
            continue

        fence_markers = re.findall(r"(?m)^```", stripped)
        if in_fence:
            fence_lines.append(stripped)
            if len(fence_markers) % 2 == 1:
                paragraphs.append(("\n\n".join(fence_lines), current_section))
                fence_lines = []
                in_fence = False
            continue

        if len(fence_markers) % 2 == 1:
            in_fence = True
            fence_lines = [stripped]
            continue

        # Update heading breadcrumb if this block opens with a markdown heading
        first_line = stripped.splitlines()[0].strip()
        heading_match = re.match(r"^(#{1,4})\s+(.+?)\s*#*$", first_line)
        if heading_match:
            level = len(heading_match.group(1))
            title = heading_match.group(2).strip()
            heading_stack = [(lvl, t) for lvl, t in heading_stack if lvl < level]
            heading_stack.append((level, title))
            current_section = " > ".join(t for _, t in heading_stack)

        paragraphs.append((stripped, current_section))

    if fence_lines:
        paragraphs.append(("\n\n".join(fence_lines), current_section))

    chunks: list[dict[str, Any]] = []
    current = ""
    chunk_section = ""

    for para, para_section in paragraphs:
        if not current:
            current = para
            chunk_section = para_section
        elif len(current) + len(para) + 2 > size:
            chunks.append(
                {
                    "content": current.strip(),
                    "section": chunk_section,
                    "chunk_index": len(chunks),
                }
            )
            tail = current[-overlap:].lstrip() if overlap > 0 else ""
            current = f"{tail}\n\n{para}" if tail else para
            chunk_section = para_section or chunk_section
        else:
            current = f"{current}\n\n{para}"
            if not chunk_section and para_section:
                chunk_section = para_section

        while len(current) > int(size * 1.5):
            chunks.append(
                {
                    "content": current[:size].strip(),
                    "section": chunk_section,
                    "chunk_index": len(chunks),
                }
            )
            step = max(1, size - overlap)
            current = current[step:].lstrip()

    if current.strip():
        chunks.append(
            {
                "content": current.strip(),
                "section": chunk_section,
                "chunk_index": len(chunks),
            }
        )

    return chunks


class _MarkdownHTMLParser(HTMLParser):
    """Lightweight HTML-to-Markdown parser for the built-in crawler fallback."""

    _IGNORED_TAGS = frozenset({"script", "style", "noscript", "svg", "nav", "footer"})

    def __init__(self, base_url: str = "") -> None:
        super().__init__(convert_charrefs=True)
        self.base_url = base_url
        self.title = ""
        self.links: list[str] = []
        self._parts: list[str] = []
        self._ignore_depth = 0
        self._in_title = False
        self._in_pre = False
        self._in_code = False
        self._link_href: str | None = None
        self._link_text: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        tag = tag.lower()
        attr_map = dict(attrs)
        if tag in self._IGNORED_TAGS:
            self._ignore_depth += 1
            return
        if self._ignore_depth > 0:
            return
        if tag == "title":
            self._in_title = True
        elif tag in {"h1", "h2", "h3", "h4"}:
            self._parts.append(f"\n\n{'#' * int(tag[1])} ")
        elif tag in {"p", "div", "section", "article"}:
            self._parts.append("\n\n")
        elif tag == "br":
            self._parts.append("\n")
        elif tag == "li":
            self._parts.append("\n- ")
        elif tag == "pre":
            self._in_pre = True
            self._parts.append("\n\n```\n")
        elif tag == "code" and not self._in_pre:
            self._in_code = True
            self._parts.append("`")
        elif tag == "a":
            href = (attr_map.get("href") or "").strip()
            if href and not href.startswith(("#", "mailto:", "javascript:")):
                resolved = urldefrag(urljoin(self.base_url, href))[0]
                if resolved:
                    self.links.append(resolved)
                self._link_href = resolved
                self._link_text = []

    def handle_endtag(self, tag: str) -> None:
        tag = tag.lower()
        if tag in self._IGNORED_TAGS and self._ignore_depth > 0:
            self._ignore_depth -= 1
            return
        if self._ignore_depth > 0:
            return
        if tag == "title":
            self._in_title = False
        elif tag in {"h1", "h2", "h3", "h4", "p"}:
            self._parts.append("\n\n")
        elif tag == "pre":
            self._in_pre = False
            self._parts.append("\n```\n\n")
        elif tag == "code" and not self._in_pre and self._in_code:
            self._in_code = False
            self._parts.append("`")
        elif tag == "a" and self._link_href is not None:
            label = "".join(self._link_text).strip() or self._link_href
            self._parts.append(f"[{label}]({self._link_href})")
            self._link_href = None
            self._link_text = []

    def handle_data(self, data: str) -> None:
        if self._ignore_depth > 0:
            return
        if self._in_title:
            self.title += data
            return
        text = data if self._in_pre else re.sub(r"\s+", " ", data)
        if self._link_href is not None:
            self._link_text.append(text)
        else:
            self._parts.append(text)

    def markdown(self) -> str:
        raw = html_lib.unescape("".join(self._parts))
        cleaned = re.sub(r"\n{3,}", "\n\n", raw)
        return cleaned.strip()


def html_to_markdown(raw_html: str, base_url: str = "") -> tuple[str, str, list[str]]:
    """Convert an HTML document to ``(title, markdown, discovered_links)``."""
    parser = _MarkdownHTMLParser(base_url=base_url)
    parser.feed(raw_html)
    parser.close()
    return parser.title.strip(), parser.markdown(), parser.links


def crawl_firecrawl(api_key: str, url: str, limit: int = 25) -> list[CrawledPage]:
    """Crawl documentation pages using Firecrawl (supporting v1 and v2 SDKs)."""
    app = FirecrawlApp(api_key=api_key)
    if hasattr(app, "crawl"):
        result = app.crawl(url, limit=limit, scrape_options={"formats": ["markdown"]})
    else:
        result = app.crawl_url(url, params={"limit": limit, "scrapeOptions": {"formats": ["markdown"]}})

    pages: list[CrawledPage] = []
    for doc in _get(result, "data", default=[]) or []:
        content = _get(doc, "markdown", default="")
        meta = _get(doc, "metadata", default={}) or {}
        page_url = _get(meta, "sourceURL", "source_url", "url", default=url)
        title = _get(meta, "title", default="") or derive_source_name(page_url)
        if isinstance(content, str) and content.strip():
            pages.append(CrawledPage(url=page_url, title=title, content=content, source_type="web"))
    return pages


def _should_follow_link(candidate: str, seed_netloc: str, seed_path: str) -> bool:
    parsed = urlparse(candidate)
    if parsed.scheme not in {"http", "https"}:
        return False
    if parsed.netloc != seed_netloc:
        return False
    lower_path = parsed.path.lower()
    if any(lower_path.endswith(ext) for ext in _SKIP_EXTENSIONS):
        return False
    if seed_path and seed_path != "/" and not parsed.path.startswith(seed_path):
        return False
    return True


def crawl_builtin(
    url: str,
    limit: int = 25,
    timeout: float = 15.0,
    client: httpx.Client | None = None,
) -> list[CrawledPage]:
    """Built-in same-origin HTTP crawler fallback when Firecrawl is not used."""
    seed = urldefrag(url.strip())[0]
    parsed_seed = urlparse(seed)
    if parsed_seed.scheme not in {"http", "https"} or not parsed_seed.netloc:
        raise ValueError(f"Invalid documentation URL: {url}")

    seed_path = parsed_seed.path.rstrip("/") or "/"
    queue: deque[str] = deque([seed])
    visited: set[str] = set()
    pages: list[CrawledPage] = []

    owns_client = client is None
    http = client or httpx.Client(
        follow_redirects=True,
        timeout=timeout,
        headers={"User-Agent": "VoiceSupportAgent/1.0 (+https://localhost)"},
    )
    try:
        while queue and len(pages) < limit:
            current = queue.popleft()
            if current in visited:
                continue
            visited.add(current)

            try:
                resp = http.get(current)
                resp.raise_for_status()
            except httpx.HTTPError:
                continue

            content_type = resp.headers.get("content-type", "").lower()
            if "html" in content_type or "<html" in resp.text[:400].lower():
                title, md, links = html_to_markdown(resp.text, base_url=str(resp.url))
                for link in links:
                    if link not in visited and _should_follow_link(link, parsed_seed.netloc, seed_path):
                        queue.append(link)
            elif "markdown" in content_type or "text/plain" in content_type:
                title = derive_source_name(current)
                md = resp.text.strip()
            else:
                continue

            if md.strip():
                pages.append(
                    CrawledPage(
                        url=str(resp.url),
                        title=title or derive_source_name(str(resp.url)),
                        content=md,
                        source_type="web",
                    )
                )
    finally:
        if owns_client:
            http.close()

    return pages


def crawl_documentation(
    url: str,
    *,
    limit: int = 25,
    crawler_backend: Literal["firecrawl", "builtin"] = "builtin",
    firecrawl_api_key: str = "",
    http_client: httpx.Client | None = None,
) -> list[CrawledPage]:
    """Crawl documentation using the resolved crawler backend."""
    if crawler_backend == "firecrawl":
        if not firecrawl_api_key.strip():
            raise ValueError("Firecrawl backend selected without an API key.")
        return crawl_firecrawl(firecrawl_api_key.strip(), url, limit=limit)
    return crawl_builtin(url, limit=limit, client=http_client)


def parse_uploaded_file(filename: str, raw_bytes: bytes) -> CrawledPage | None:
    """Parse an uploaded text, markdown, HTML, or JSON file into a ``CrawledPage``."""
    text = raw_bytes.decode("utf-8", errors="replace").strip()
    if not text:
        return None

    lower = filename.lower()
    title = filename
    if lower.endswith((".html", ".htm")):
        parsed_title, md, _ = html_to_markdown(text)
        title = parsed_title or filename
        content = md
    elif lower.endswith(".json"):
        try:
            content = "```json\n" + json.dumps(json.loads(text), indent=2) + "\n```"
        except json.JSONDecodeError:
            content = text
    else:
        content = text

    if not content.strip():
        return None

    return CrawledPage(
        url=f"upload://{filename}",
        title=title,
        content=content,
        source_type="file",
    )
