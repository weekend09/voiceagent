"""Unit tests for backend resolution, streaming filter, Ollama/extractive fallback, and speech."""

from __future__ import annotations

import unittest

from voice_agent.config import ProviderConfig, resolve_backends
from voice_agent.knowledge_base import RetrievedHit
from voice_agent.llm import (
    StreamFollowupFilter,
    build_rag_context,
    clean_for_speech,
    stream_rag_answer,
)
from voice_agent.speech import synthesize_speech


class LLMAndSpeechTests(unittest.TestCase):
    def test_resolve_backends_primary_and_fallbacks(self) -> None:
        # Primary cloud config
        cloud_cfg = ProviderConfig(
            qdrant_url="https://qdrant.example.com",
            firecrawl_api_key="fc-123",
            openai_api_key="sk-123",
        )
        res_cloud = resolve_backends(cloud_cfg, ollama_available=True, local_tts_available=True)
        self.assertEqual(
            (res_cloud.qdrant, res_cloud.crawler, res_cloud.llm, res_cloud.tts, res_cloud.stt),
            ("cloud", "firecrawl", "openai", "openai", "openai"),
        )

        # No cloud keys, Ollama available
        local_cfg = ProviderConfig()
        res_ollama = resolve_backends(local_cfg, ollama_available=True, local_tts_available=False)
        self.assertEqual(
            (res_ollama.qdrant, res_ollama.crawler, res_ollama.llm, res_ollama.tts, res_ollama.stt),
            ("local", "builtin", "ollama", "script_only", "unavailable"),
        )

        # Fully offline without Ollama
        res_offline = resolve_backends(local_cfg, ollama_available=False, local_tts_available=False)
        self.assertEqual(res_offline.llm, "extractive")

    def test_stream_followup_filter_handles_split_marker_chunks(self) -> None:
        flt = StreamFollowupFilter()
        chunks = [
            "Here is the answer.",
            "\n\nUse `Bearer` auth.<<",
            "<FOLLOWUPS>[\"Check headers?\",",
            " \"Test with curl?\"]",
        ]
        visible = "".join(flt.feed(c) for c in chunks) + flt.finish()
        self.assertEqual(visible, "Here is the answer.\n\nUse `Bearer` auth.")
        self.assertEqual(flt.followups, ["Check headers?", "Test with curl?"])

    def test_stream_followup_filter_flushes_false_alarm_angle_brackets(self) -> None:
        flt = StreamFollowupFilter()
        visible = flt.feed("Use <<placeholder>> here") + flt.finish()
        self.assertEqual(visible, "Use <<placeholder>> here")
        self.assertEqual(flt.followups, [])

    def test_extractive_fallback_streams_answer_and_followups(self) -> None:
        hits = [
            RetrievedHit(
                content="Set `OPENAI_API_KEY` in your `.env` file.",
                url="https://docs.example.com/setup",
                title="Setup Guide",
                section="Setup > Env",
                source_id="s1",
                source_name="Example Docs",
                source_type="web",
                score=0.92,
            )
        ]
        followups: list[str] = []
        answer = "".join(
            stream_rag_answer(
                "How do I set my key?",
                hits,
                history=[],
                llm_backend="extractive",
                cfg=ProviderConfig(),
                followups_out=followups,
            )
        )
        self.assertIn("Setup Guide", answer)
        self.assertIn("OPENAI_API_KEY", answer)
        self.assertTrue(followups)

    def test_build_rag_context_includes_history_and_excerpts(self) -> None:
        hits = [
            RetrievedHit(
                content="Rate limit is 60 req/min.",
                url="https://docs.example.com/limits",
                title="Limits",
                section="Quotas",
                source_id="s1",
                source_name="Docs",
                source_type="web",
                score=0.88,
            )
        ]
        history = [
            {"role": "user", "content": "What is the API URL?"},
            {"role": "assistant", "answer": "Use https://api.example.com."},
        ]
        ctx = build_rag_context("What about rate limits?", hits, history)
        self.assertIn("Earlier conversation:", ctx)
        self.assertIn("Rate limit is 60 req/min.", ctx)

    def test_clean_for_speech_and_script_only_tts(self) -> None:
        raw = "## Step 1\nRun `pip install x` and visit [Docs](https://docs.example.com)."
        spoken = clean_for_speech(raw)
        self.assertNotIn("##", spoken)
        self.assertNotIn("https://", spoken)
        self.assertIn("Docs", spoken)

        audio = synthesize_speech(spoken, tts_backend="script_only")
        self.assertIsNone(audio.audio_bytes)
        self.assertEqual(audio.backend, "script_only")


if __name__ == "__main__":
    unittest.main()
