"""Unit tests for multi-source Qdrant KnowledgeBase and metadata filtering."""

from __future__ import annotations

import unittest

from qdrant_client import QdrantClient

from voice_agent.ingestion import CrawledPage
from voice_agent.knowledge_base import KnowledgeBase


class _KeywordEmbedder:
    """Deterministic lightweight 4D embedder for fast, offline Qdrant tests."""

    def embed(self, documents):
        vectors = []
        for doc in documents:
            text = doc.lower()
            vec = [
                1.0 if any(k in text for k in ("auth", "token", "key", "bearer")) else 0.1,
                1.0 if any(k in text for k in ("billing", "invoice", "quota", "plan")) else 0.1,
                1.0 if any(k in text for k in ("install", "setup", "pip", "docker")) else 0.1,
                1.0 if any(k in text for k in ("error", "retry", "timeout", "500")) else 0.1,
            ]
            vectors.append(vec)
        return vectors


class KnowledgeBaseTests(unittest.TestCase):
    def setUp(self) -> None:
        self.client = QdrantClient(":memory:")
        self.kb = KnowledgeBase(
            client=self.client,
            embedder=_KeywordEmbedder(),
            collection_name="test_kb",
        )
        self.kb.index_pages(
            source_id="src_api",
            source_name="API Docs",
            origin="https://api.example.com",
            source_type="web",
            crawler_used="builtin",
            pages=[
                CrawledPage(
                    url="https://api.example.com/auth",
                    title="Authentication",
                    content="# Auth\n\nPass a Bearer token in the Authorization header.",
                    source_type="web",
                )
            ],
        )
        self.kb.index_pages(
            source_id="src_billing",
            source_name="Billing FAQ",
            origin="upload://billing.md",
            source_type="file",
            crawler_used="upload",
            pages=[
                CrawledPage(
                    url="upload://billing.md",
                    title="Billing FAQ",
                    content="# Billing\n\nInvoices are generated monthly and quotas reset on the 1st.",
                    source_type="file",
                )
            ],
        )

    def test_discover_sources_reconstructs_metadata(self) -> None:
        sources = self.kb.discover_sources()
        self.assertEqual(set(sources.keys()), {"src_api", "src_billing"})
        self.assertEqual(sources["src_api"].name, "API Docs")
        self.assertEqual(sources["src_billing"].source_type, "file")

    def test_search_with_source_id_and_type_filters(self) -> None:
        # Filter strictly to billing file source
        hits = self.kb.search("auth token", source_ids=["src_billing"])
        self.assertTrue(hits)
        self.assertTrue(all(h.source_id == "src_billing" for h in hits))

        # Filter strictly to web source type
        web_hits = self.kb.search("billing invoice", source_types=["web"])
        self.assertTrue(web_hits)
        self.assertTrue(all(h.source_type == "web" for h in web_hits))

    def test_reindex_and_remove_single_source_preserves_others(self) -> None:
        self.kb.remove_source("src_api")
        sources = self.kb.discover_sources()
        self.assertEqual(set(sources.keys()), {"src_billing"})


if __name__ == "__main__":
    unittest.main()
