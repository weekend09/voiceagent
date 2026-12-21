"""Unit tests for ingestion: chunking, HTML-to-Markdown, crawler fallback, and uploads."""

from __future__ import annotations

import unittest

import httpx

from voice_agent.ingestion import (
    chunk_markdown,
    crawl_builtin,
    derive_source_id,
    derive_source_name,
    html_to_markdown,
    parse_uploaded_file,
)


class IngestionTests(unittest.TestCase):
    def test_chunk_markdown_tracks_section_headings_and_ignores_code_comments(self) -> None:
        md = (
            "# Auth Guide\n\n"
            "Use bearer tokens for all requests.\n\n"
            "```python\n"
            "# this comment is NOT a heading\n"
            "headers = {'Authorization': 'Bearer x'}\n"
            "```\n\n"
            "## API Keys\n\n"
            "Rotate keys every 90 days."
        )
        chunks = chunk_markdown(md, size=140, overlap=20)
        self.assertGreaterEqual(len(chunks), 2)
        self.assertEqual(chunks[0]["section"], "Auth Guide")
        self.assertIn("Auth Guide > API Keys", [c["section"] for c in chunks])
        # Code block comment must not become a section heading
        self.assertFalse(any("NOT a heading" in c["section"] for c in chunks))

    def test_html_to_markdown_extracts_title_links_and_strips_nav(self) -> None:
        raw = (
            "<html><head><title>API Docs</title></head><body>"
            "<nav><a href='/ignore'>Nav</a></nav>"
            "<main><h1>Getting Started</h1>"
            "<p>Read the <a href='/auth'>Auth guide</a>.</p>"
            "<pre>curl https://api.example.com</pre>"
            "</main></body></html>"
        )
        title, md, links = html_to_markdown(raw, base_url="https://docs.example.com/start")
        self.assertEqual(title, "API Docs")
        self.assertIn("# Getting Started", md)
        self.assertIn("[Auth guide](https://docs.example.com/auth)", md)
        self.assertNotIn("Nav", md)
        self.assertEqual(links, ["https://docs.example.com/auth"])

    def test_crawl_builtin_follows_same_origin_links_within_limit(self) -> None:
        pages_map = {
            "https://docs.example.com/docs": (
                "<html><title>Home</title><body><h1>Docs</h1>"
                "<p>Welcome.</p>"
                "<a href='/docs/auth'>Auth</a>"
                "<a href='https://other.example.com/ext'>External</a>"
                "<a href='/docs/logo.png'>Logo</a>"
                "</body></html>"
            ),
            "https://docs.example.com/docs/auth": (
                "<html><title>Auth</title><body><h2>Tokens</h2><p>Use Bearer auth.</p></body></html>"
            ),
        }

        def handler(request: httpx.Request) -> httpx.Response:
            body = pages_map.get(str(request.url))
            if body is None:
                return httpx.Response(404)
            return httpx.Response(200, text=body, headers={"content-type": "text/html"})

        transport = httpx.MockTransport(handler)
        with httpx.Client(transport=transport) as client:
            pages = crawl_builtin("https://docs.example.com/docs", limit=5, client=client)

        self.assertEqual(len(pages), 2)
        self.assertEqual({p.title for p in pages}, {"Home", "Auth"})

    def test_parse_uploaded_file_formats(self) -> None:
        md_page = parse_uploaded_file("runbook.md", b"# Runbook\n\nRestart worker.")
        self.assertIsNotNone(md_page)
        assert md_page is not None
        self.assertEqual(md_page.source_type, "file")
        self.assertEqual(md_page.url, "upload://runbook.md")

        json_page = parse_uploaded_file("config.json", b'{"retries": 3}')
        self.assertIsNotNone(json_page)
        assert json_page is not None
        self.assertIn("```json", json_page.content)

    def test_derive_source_id_and_name(self) -> None:
        self.assertEqual(
            derive_source_id("https://docs.example.com"),
            derive_source_id("https://docs.example.com"),
        )
        self.assertEqual(derive_source_name("upload://faq.md"), "faq.md")
        self.assertEqual(derive_source_name("https://docs.example.com/v2/auth"), "docs.example.com/v2")


if __name__ == "__main__":
    unittest.main()
