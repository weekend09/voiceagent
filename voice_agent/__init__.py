"""Customer Support Voice Agent core package."""

from voice_agent.config import (
    CHUNK_OVERLAP,
    CHUNK_SIZE,
    DEFAULT_COLLECTION,
    DEFAULT_OLLAMA_MODEL,
    DEFAULT_OLLAMA_URL,
    DEFAULT_OPENAI_MODEL,
    DEFAULT_STT_MODEL,
    DEFAULT_TTS_MODEL,
    DELIVERY_STYLE,
    HISTORY_TURNS,
    TOP_K,
    VOICES,
    ProviderConfig,
    ResolvedBackends,
    resolve_backends,
)

__all__ = [
    "CHUNK_OVERLAP",
    "CHUNK_SIZE",
    "DEFAULT_COLLECTION",
    "DEFAULT_OLLAMA_MODEL",
    "DEFAULT_OLLAMA_URL",
    "DEFAULT_OPENAI_MODEL",
    "DEFAULT_STT_MODEL",
    "DEFAULT_TTS_MODEL",
    "DELIVERY_STYLE",
    "HISTORY_TURNS",
    "TOP_K",
    "VOICES",
    "ProviderConfig",
    "ResolvedBackends",
    "resolve_backends",
]
