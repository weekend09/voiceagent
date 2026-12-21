"""Streamlit AppTest integration tests for customer_support_voice_agent.py."""

from __future__ import annotations

from pathlib import Path
import sys
import unittest
from unittest.mock import patch

from qdrant_client import QdrantClient
from streamlit.testing.v1 import AppTest

APP_DIR = Path(__file__).resolve().parents[1]
APP_PATH = APP_DIR / "customer_support_voice_agent.py"
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

from voice_agent.ingestion import CrawledPage  # noqa: E402
from voice_agent.knowledge_base import KnowledgeBase  # noqa: E402


class _FastEmbedder:
    def embed(self, documents):
        return [[1.0, 0.2, 0.3, 0.4] for _ in documents]


class StreamlitAppTests(unittest.TestCase):
    def _run_app(self, qdrant_client: QdrantClient | None = None) -> AppTest:
        client = qdrant_client or QdrantClient(":memory:")
        embedder = _FastEmbedder()
        at = AppTest.from_file(str(APP_PATH), default_timeout=15)
        at.session_state["cfg_qdrant_mode"] = "memory"
        at.session_state["cfg_llm_mode"] = "extractive"
        at.session_state["cfg_tts_mode"] = "script_only"

        with (
            patch("voice_agent.knowledge_base.create_qdrant_client", return_value=client),
            patch("voice_agent.knowledge_base.create_embedding_model", return_value=embedder),
            patch("voice_agent.llm.is_ollama_reachable", return_value=False),
            patch("voice_agent.speech.is_local_tts_available", return_value=False),
        ):
            at.run()
        return at

    def test_initial_render_without_api_keys(self) -> None:
        at = self._run_app()
        self.assertFalse(at.exception)
        self.assertEqual(at.title[0].value, "Customer support voice agent")
        self.assertTrue(at.chat_input)

    def test_chat_turn_with_preindexed_sources_and_metadata_filter(self) -> None:
        client = QdrantClient(":memory:")
        embedder = _FastEmbedder()
        kb = KnowledgeBase(client=client, embedder=embedder, collection_name="support_docs_kb")
        kb.index_pages(
            source_id="src_1",
            source_name="API Docs",
            origin="https://docs.example.com",
            source_type="web",
            crawler_used="builtin",
            pages=[
                CrawledPage(
                    url="https://docs.example.com/auth",
                    title="Authentication",
                    content="# Auth\n\nSend `Authorization: Bearer <token>` on every request.",
                    source_type="web",
                )
            ],
        )

        with (
            patch("voice_agent.knowledge_base.create_qdrant_client", return_value=client),
            patch("voice_agent.knowledge_base.create_embedding_model", return_value=embedder),
            patch("voice_agent.llm.is_ollama_reachable", return_value=False),
            patch("voice_agent.speech.is_local_tts_available", return_value=False),
        ):
            at = AppTest.from_file(str(APP_PATH), default_timeout=15)
            at.session_state["cfg_qdrant_mode"] = "memory"
            at.session_state["cfg_llm_mode"] = "extractive"
            at.session_state["cfg_tts_mode"] = "script_only"
            at.run()
            self.assertFalse(at.exception)
            self.assertIn("src_1", at.session_state["sources"])

            at.chat_input(key="chat_input").set_value("How do I authenticate?").run()
            self.assertFalse(at.exception)

            history = at.session_state["chats"][at.session_state["chat_id"]]
            self.assertEqual(len(history), 2)
            self.assertEqual(history[0]["role"], "user")
            self.assertEqual(history[1]["role"], "assistant")
            self.assertIn("Authorization: Bearer", history[1]["answer"])
            self.assertTrue(history[1]["sources"])
            self.assertTrue(history[1]["followups"])

            # Start a new chat and verify empty conversation opens
            at.sidebar.button[0].click().run()
            self.assertFalse(at.exception)
            self.assertEqual(at.session_state["chats"][at.session_state["chat_id"]], [])


if __name__ == "__main__":
    unittest.main()
