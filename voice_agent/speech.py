"""Text-to-speech synthesis and speech-to-text transcription with local fallback."""

from __future__ import annotations

import os
import tempfile
from dataclasses import dataclass
from typing import Any, Literal

from openai import OpenAI

from voice_agent.config import DEFAULT_STT_MODEL, DEFAULT_TTS_MODEL, DELIVERY_STYLE


@dataclass(frozen=True)
class AudioResult:
    """Generated spoken audio payload and metadata."""

    audio_bytes: bytes | None
    audio_format: str | None
    backend: Literal["openai", "local", "script_only"]
    note: str = ""


def is_local_tts_available() -> bool:
    """Return True if local Windows SAPI speech synthesis is available."""
    try:
        import pythoncom  # type: ignore[import-untyped]
        import win32com.client  # type: ignore[import-untyped]

        _ = (pythoncom, win32com)
        return os.name == "nt"
    except Exception:
        return False


def _synthesize_local_sapi(text: str) -> bytes:
    """Synthesize spoken WAV bytes locally via Windows SAPI."""
    import pythoncom  # type: ignore[import-untyped]
    import win32com.client  # type: ignore[import-untyped]

    pythoncom.CoInitialize()
    tmp_path = ""
    try:
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
            tmp_path = tmp.name

        voice = win32com.client.Dispatch("SAPI.SpVoice")
        stream = win32com.client.Dispatch("SAPI.SpFileStream")
        stream.Open(tmp_path, 3)  # SSFMCreateForWrite = 3
        voice.AudioOutputStream = stream
        voice.Speak(text[:4000])
        stream.Close()

        with open(tmp_path, "rb") as fh:
            return fh.read()
    finally:
        if tmp_path and os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass
        pythoncom.CoUninitialize()


def synthesize_speech(
    spoken_script: str,
    *,
    tts_backend: Literal["openai", "local", "script_only"],
    openai_api_key: str = "",
    voice: str = "coral",
) -> AudioResult:
    """Synthesize spoken audio using OpenAI TTS or a local fallback."""
    script = spoken_script.strip()[:4000]
    if not script or tts_backend == "script_only":
        return AudioResult(
            audio_bytes=None,
            audio_format=None,
            backend="script_only",
            note="Script-only mode active.",
        )

    if tts_backend == "openai":
        if not openai_api_key.strip():
            return AudioResult(
                audio_bytes=None,
                audio_format=None,
                backend="script_only",
                note="OpenAI API key missing; showing spoken script only.",
            )
        speech = OpenAI(api_key=openai_api_key.strip()).audio.speech.create(
            model=DEFAULT_TTS_MODEL,
            voice=voice,
            input=script,
            instructions=DELIVERY_STYLE,
            response_format="mp3",
        )
        return AudioResult(
            audio_bytes=speech.content,
            audio_format="audio/mp3",
            backend="openai",
        )

    # Local fallback
    try:
        wav_bytes = _synthesize_local_sapi(script)
        if wav_bytes:
            return AudioResult(
                audio_bytes=wav_bytes,
                audio_format="audio/wav",
                backend="local",
                note="Synthesized locally using system speech engine.",
            )
    except Exception as exc:
        return AudioResult(
            audio_bytes=None,
            audio_format=None,
            backend="script_only",
            note=f"Local speech unavailable ({exc}); showing spoken script instead.",
        )

    return AudioResult(
        audio_bytes=None,
        audio_format=None,
        backend="script_only",
        note="Showing spoken script.",
    )


def transcribe_audio(audio_file: Any, *, openai_api_key: str) -> str:
    """Transcribe a recorded audio clip using OpenAI speech-to-text."""
    if not openai_api_key.strip():
        raise ValueError("Voice transcription requires an OpenAI API key.")

    client = OpenAI(api_key=openai_api_key.strip())
    for model in (DEFAULT_STT_MODEL, "whisper-1"):
        try:
            if hasattr(audio_file, "seek"):
                audio_file.seek(0)
            transcript = client.audio.transcriptions.create(model=model, file=audio_file)
            text = getattr(transcript, "text", "") or ""
            if text.strip():
                return text.strip()
        except Exception:
            if model == "whisper-1":
                raise
    return ""
