"""Configuration models and backend resolution for the Customer Support Voice Agent."""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Literal

VOICES: list[str] = [
    "alloy",
    "ash",
    "ballad",
    "coral",
    "echo",
    "fable",
    "onyx",
    "nova",
    "sage",
    "shimmer",
    "verse",
]

DEFAULT_TTS_MODEL = "gpt-4o-mini-tts"
DEFAULT_STT_MODEL = "gpt-4o-mini-transcribe"
DEFAULT_OPENAI_MODEL = "gpt-4o"
DEFAULT_OLLAMA_URL = "http://localhost:11434"
DEFAULT_OLLAMA_MODEL = "llama3.2"
DEFAULT_QDRANT_LOCAL_PATH = "./.qdrant_local"
DEFAULT_COLLECTION = "support_docs_kb"

DELIVERY_STYLE = (
    "Speak like a friendly, calm support specialist. "
    "Moderate pace, brief pauses between steps."
)

CHUNK_SIZE = 1200
CHUNK_OVERLAP = 150
TOP_K = 4
HISTORY_TURNS = 4

QdrantMode = Literal["auto", "cloud", "local", "memory"]
CrawlerMode = Literal["auto", "firecrawl", "builtin"]
LLMMode = Literal["auto", "openai", "ollama", "extractive"]
TTSMode = Literal["auto", "openai", "local", "script_only"]


@dataclass(frozen=True)
class ProviderConfig:
    """User-supplied credentials, endpoints, and backend selection preferences."""

    qdrant_mode: QdrantMode = "auto"
    qdrant_url: str = ""
    qdrant_api_key: str = ""
    qdrant_local_path: str = DEFAULT_QDRANT_LOCAL_PATH
    collection_name: str = DEFAULT_COLLECTION

    crawler_mode: CrawlerMode = "auto"
    firecrawl_api_key: str = ""

    llm_mode: LLMMode = "auto"
    openai_api_key: str = ""
    openai_model: str = DEFAULT_OPENAI_MODEL
    ollama_base_url: str = DEFAULT_OLLAMA_URL
    ollama_model: str = DEFAULT_OLLAMA_MODEL

    tts_mode: TTSMode = "auto"
    voice: str = "coral"
    enable_audio: bool = True

    @classmethod
    def from_env(cls) -> ProviderConfig:
        """Create a default configuration populated from environment variables."""
        return cls(
            qdrant_url=os.getenv("QDRANT_URL", "").strip(),
            qdrant_api_key=os.getenv("QDRANT_API_KEY", "").strip(),
            qdrant_local_path=os.getenv("QDRANT_LOCAL_PATH", DEFAULT_QDRANT_LOCAL_PATH).strip()
            or DEFAULT_QDRANT_LOCAL_PATH,
            firecrawl_api_key=os.getenv("FIRECRAWL_API_KEY", "").strip(),
            openai_api_key=os.getenv("OPENAI_API_KEY", "").strip(),
            ollama_base_url=os.getenv("OLLAMA_BASE_URL", DEFAULT_OLLAMA_URL).strip()
            or DEFAULT_OLLAMA_URL,
            ollama_model=os.getenv("OLLAMA_MODEL", DEFAULT_OLLAMA_MODEL).strip()
            or DEFAULT_OLLAMA_MODEL,
        )


@dataclass(frozen=True)
class ResolvedBackends:
    """Resolved runtime backends after applying primary/fallback rules."""

    qdrant: Literal["cloud", "local", "memory"]
    crawler: Literal["firecrawl", "builtin"]
    llm: Literal["openai", "ollama", "extractive"]
    tts: Literal["openai", "local", "script_only"]
    stt: Literal["openai", "unavailable"]


def resolve_backends(
    cfg: ProviderConfig,
    *,
    ollama_available: bool = False,
    local_tts_available: bool = False,
) -> ResolvedBackends:
    """Resolve active backends from configuration and local service availability."""
    has_qdrant_cloud = bool(cfg.qdrant_url.strip())
    if cfg.qdrant_mode == "cloud":
        qdrant: Literal["cloud", "local", "memory"] = "cloud" if has_qdrant_cloud else "local"
    elif cfg.qdrant_mode == "memory":
        qdrant = "memory"
    elif cfg.qdrant_mode == "local":
        qdrant = "local"
    else:
        qdrant = "cloud" if has_qdrant_cloud else "local"

    has_firecrawl = bool(cfg.firecrawl_api_key.strip())
    if cfg.crawler_mode == "firecrawl" and has_firecrawl:
        crawler: Literal["firecrawl", "builtin"] = "firecrawl"
    elif cfg.crawler_mode == "builtin":
        crawler = "builtin"
    else:
        crawler = "firecrawl" if has_firecrawl else "builtin"

    has_openai = bool(cfg.openai_api_key.strip())
    if cfg.llm_mode == "openai" and has_openai:
        llm: Literal["openai", "ollama", "extractive"] = "openai"
    elif cfg.llm_mode == "ollama" and ollama_available:
        llm = "ollama"
    elif cfg.llm_mode == "extractive":
        llm = "extractive"
    else:
        if has_openai:
            llm = "openai"
        elif ollama_available:
            llm = "ollama"
        else:
            llm = "extractive"

    if not cfg.enable_audio or cfg.tts_mode == "script_only":
        tts: Literal["openai", "local", "script_only"] = "script_only"
    elif cfg.tts_mode == "openai" and has_openai:
        tts = "openai"
    elif cfg.tts_mode == "local" and local_tts_available:
        tts = "local"
    else:
        if has_openai:
            tts = "openai"
        elif local_tts_available:
            tts = "local"
        else:
            tts = "script_only"

    stt: Literal["openai", "unavailable"] = "openai" if has_openai else "unavailable"
    return ResolvedBackends(
        qdrant=qdrant,
        crawler=crawler,
        llm=llm,
        tts=tts,
        stt=stt,
    )
