"""Streaming RAG synthesis, follow-up extraction, Ollama fallback, and speech scripting."""

from __future__ import annotations

import asyncio
import json
import os
import queue
import re
import threading
from typing import Any, Iterator, Literal, Sequence

import httpx
from agents import Agent, Runner

from voice_agent.config import (
    DEFAULT_OLLAMA_MODEL,
    DEFAULT_OLLAMA_URL,
    HISTORY_TURNS,
    ProviderConfig,
)
from voice_agent.knowledge_base import RetrievedHit

FOLLOWUP_MARKER = "<<<FOLLOWUPS>>>"

PROCESSOR_INSTRUCTIONS = """You are a helpful customer support specialist for a product's documentation.
Answer ONLY from the documentation excerpts provided. If they do not contain the answer, say so
plainly and suggest what the user could check next. Be accurate, concise, and well structured.
Use the earlier conversation to resolve follow-up questions.
Cite relevant sections or source names inline when helpful.

At the very end of your response, on a new line, append 2 or 3 short contextual follow-up
questions (4 to 7 words each) in this exact format:
<<<FOLLOWUPS>>>["Question 1?", "Question 2?", "Question 3?"]"""

TTS_INSTRUCTIONS = """Rewrite the support answer so it sounds natural when read aloud.
Remove markdown, code blocks, URLs, and symbols. Describe code or commands in words, or say
that they are shown on screen. Use short sentences, spell out abbreviations where helpful,
and keep every fact unchanged. Return only the spoken script."""


def history_block(history: Sequence[dict[str, Any]]) -> str:
    """Format the most recent conversation turns for context continuity."""
    pairs: list[str] = []
    pending_question: str | None = None
    for msg in history:
        role = msg.get("role")
        if role == "user":
            pending_question = str(msg.get("content", "")).strip()
        elif role == "assistant" and pending_question is not None:
            answer = str(msg.get("answer") or msg.get("content") or "").strip()
            if answer:
                pairs.append(f"User: {pending_question}\nAssistant: {answer}")
            pending_question = None

    recent = pairs[-HISTORY_TURNS:]
    if not recent:
        return ""
    return "Earlier conversation:\n" + "\n\n".join(recent) + "\n\n"


def build_rag_context(
    query: str,
    hits: Sequence[RetrievedHit],
    history: Sequence[dict[str, Any]],
) -> str:
    """Construct the grounded RAG prompt from history, retrieved hits, and user query."""
    excerpts: list[str] = []
    for idx, hit in enumerate(hits, 1):
        header_parts = [p for p in (hit.source_name, hit.section, hit.url) if p]
        header = " | ".join(header_parts)
        excerpts.append(f"[Excerpt {idx}] ({header})\n{hit.content}")

    excerpts_text = "\n\n".join(excerpts) if excerpts else "(No matching documentation excerpts found.)"
    return (
        f"{history_block(history)}"
        f"Documentation excerpts:\n\n{excerpts_text}"
        f"\n\nCustomer question: {query}"
    )


class StreamFollowupFilter:
    """Incrementally strips a trailing ``<<<FOLLOWUPS>>>[...]`` marker while streaming."""

    def __init__(self, marker: str = FOLLOWUP_MARKER) -> None:
        self.marker = marker
        self._buffer = ""
        self._capturing_marker = False
        self._marker_tail = ""
        self.followups: list[str] = []

    def feed(self, chunk: str) -> str:
        """Accept a streamed text delta and return the safe visible prefix."""
        if not chunk:
            return ""
        if self._capturing_marker:
            self._marker_tail += chunk
            return ""

        self._buffer += chunk
        idx = self._buffer.find(self.marker)
        if idx != -1:
            visible = self._buffer[:idx]
            self._marker_tail = self._buffer[idx + len(self.marker) :]
            self._buffer = ""
            self._capturing_marker = True
            return visible

        # Hold back only a short suffix if it could be the start of the marker.
        hold = 0
        max_check = min(len(self._buffer), len(self.marker) - 1)
        for length in range(max_check, 0, -1):
            if self.marker.startswith(self._buffer[-length:]):
                hold = length
                break

        if hold:
            visible = self._buffer[:-hold]
            self._buffer = self._buffer[-hold:]
            return visible

        visible = self._buffer
        self._buffer = ""
        return visible

    def finish(self) -> str:
        """Flush any non-marker buffered suffix and parse extracted follow-ups."""
        remainder = ""
        if self._buffer and not self._capturing_marker:
            remainder = self._buffer
            self._buffer = ""

        if self._marker_tail:
            self.followups = _parse_followups_json(self._marker_tail)
        return remainder.rstrip()


def _parse_followups_json(raw: str) -> list[str]:
    match = re.search(r"\[[\s\S]*?\]", raw)
    if not match:
        return []
    try:
        parsed = json.loads(match.group(0))
    except json.JSONDecodeError:
        return []
    if not isinstance(parsed, list):
        return []
    cleaned = [str(item).strip() for item in parsed if isinstance(item, str) and item.strip()]
    return cleaned[:3]


def default_followups(query: str, hits: Sequence[RetrievedHit]) -> list[str]:
    """Fallback follow-up suggestions when a backend does not return structured ones."""
    if not hits:
        return [
            "Which documentation sources are indexed?",
            "How do I add another docs URL?",
        ]
    topic = hits[0].section.split(">")[-1].strip() if hits[0].section else hits[0].title
    topic = (topic or "this topic")[:36]
    return [
        f"Show a step-by-step checklist for {topic}",
        "What common errors happen here?",
        "Summarize this for a support ticket",
    ]


def list_ollama_models(base_url: str = DEFAULT_OLLAMA_URL, timeout: float = 1.5) -> list[str]:
    """Return locally pulled Ollama model names, or ``[]`` when Ollama is unreachable."""
    url = base_url.rstrip("/") + "/api/tags"
    try:
        resp = httpx.get(url, timeout=timeout)
        resp.raise_for_status()
        data = resp.json()
        models = [m.get("name", "") for m in data.get("models", []) if m.get("name")]
        return models
    except Exception:
        return []


def is_ollama_reachable(base_url: str = DEFAULT_OLLAMA_URL, timeout: float = 1.2) -> bool:
    """Return True if an Ollama server responds on ``/api/tags``."""
    url = base_url.rstrip("/") + "/api/tags"
    try:
        resp = httpx.get(url, timeout=timeout)
        return resp.status_code == 200
    except Exception:
        return False


def _stream_openai_agent(
    context: str,
    *,
    api_key: str,
    model: str,
) -> Iterator[str]:
    """Run ``openai-agents`` ``Runner.run_streamed`` in a worker thread and yield text deltas."""
    os.environ["OPENAI_API_KEY"] = api_key
    agent = Agent(
        name="Documentation Support Specialist",
        instructions=PROCESSOR_INSTRUCTIONS,
        model=model,
    )

    q: queue.Queue[tuple[str, Any]] = queue.Queue()

    async def _produce() -> None:
        try:
            result = Runner.run_streamed(agent, context)
            async for event in result.stream_events():
                if event.type == "raw_response_event":
                    data = event.data
                    if getattr(data, "type", None) == "response.output_text.delta":
                        delta = getattr(data, "delta", "")
                        if delta:
                            q.put(("delta", delta))
        except Exception as exc:
            q.put(("error", exc))
        finally:
            q.put(("done", None))

    thread = threading.Thread(target=lambda: asyncio.run(_produce()), daemon=True)
    thread.start()

    while True:
        kind, payload = q.get()
        if kind == "delta":
            yield payload
        elif kind == "error":
            raise payload
        else:
            break
    thread.join(timeout=1.0)


def _stream_ollama(
    context: str,
    *,
    base_url: str,
    model: str,
    system_prompt: str = PROCESSOR_INSTRUCTIONS,
) -> Iterator[str]:
    """Stream chat completions from a local Ollama server."""
    endpoint = base_url.rstrip("/") + "/api/chat"
    payload = {
        "model": model or DEFAULT_OLLAMA_MODEL,
        "stream": True,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": context},
        ],
    }
    with httpx.stream("POST", endpoint, json=payload, timeout=90.0) as resp:
        resp.raise_for_status()
        for line in resp.iter_lines():
            if not line:
                continue
            data = json.loads(line)
            content = data.get("message", {}).get("content", "")
            if content:
                yield content
            if data.get("done"):
                break


def _stream_extractive_fallback(
    query: str,
    hits: Sequence[RetrievedHit],
) -> Iterator[str]:
    """Deterministic offline fallback when neither OpenAI nor Ollama is configured."""
    if not hits:
        text = (
            "I couldn't find matching sections in the indexed documentation for that question, "
            "and no LLM backend (OpenAI or local Ollama) is currently active.\n\n"
            "Try selecting more documentation sources in the filter bar, or add an OpenAI key / "
            "start a local Ollama server in the sidebar."
        )
    else:
        lines = [
            f"Showing the top **{len(hits)}** matching documentation excerpts for _{query}_ "
            "(offline extractive fallback — connect OpenAI or local Ollama for full synthesis):\n"
        ]
        for idx, hit in enumerate(hits, 1):
            label = hit.title or hit.source_name or "Documentation"
            section = f" — `{hit.section}`" if hit.section else ""
            snippet = hit.content.strip()
            if len(snippet) > 480:
                snippet = snippet[:480].rstrip() + "..."
            lines.append(f"**{idx}. {label}**{section} *(score {hit.score:.2f})*\n{snippet}\n")
        text = "\n".join(lines)

    for token in re.findall(r"\s*\S+", text):
        yield token


def stream_rag_answer(
    query: str,
    hits: Sequence[RetrievedHit],
    history: Sequence[dict[str, Any]],
    *,
    llm_backend: Literal["openai", "ollama", "extractive"],
    cfg: ProviderConfig,
    followups_out: list[str],
) -> Iterator[str]:
    """Stream a grounded answer while capturing extracted follow-ups into ``followups_out``."""
    context = build_rag_context(query, hits, history)
    if llm_backend == "openai":
        raw_stream = _stream_openai_agent(
            context,
            api_key=cfg.openai_api_key,
            model=cfg.openai_model,
        )
    elif llm_backend == "ollama":
        raw_stream = _stream_ollama(
            context,
            base_url=cfg.ollama_base_url,
            model=cfg.ollama_model,
        )
    else:
        raw_stream = _stream_extractive_fallback(query, hits)

    marker_filter = StreamFollowupFilter()
    for delta in raw_stream:
        visible = marker_filter.feed(delta)
        if visible:
            yield visible

    tail = marker_filter.finish()
    if tail:
        yield tail

    extracted = marker_filter.followups or default_followups(query, hits)
    followups_out.clear()
    followups_out.extend(extracted)


def clean_for_speech(text: str) -> str:
    """Deterministically normalize markdown into a clean speakable script."""
    cleaned = text.replace(FOLLOWUP_MARKER, "")
    cleaned = re.sub(r"```[\s\S]*?```", " The code example is shown on screen. ", cleaned)
    cleaned = re.sub(r"!\[[^\]]*\]\([^)]+\)", "", cleaned)
    cleaned = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", cleaned)
    cleaned = re.sub(r"https?://\S+", "the link shown on screen", cleaned)
    cleaned = re.sub(r"`([^`]+)`", r"\1", cleaned)
    cleaned = re.sub(r"(?m)^#{1,6}\s*", "", cleaned)
    cleaned = re.sub(r"(?m)^[-*+]\s+", "", cleaned)
    cleaned = re.sub(r"\*{1,3}([^*]+)\*{1,3}", r"\1", cleaned)
    cleaned = re.sub(r"_{1,2}([^_]+)_{1,2}", r"\1", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned


def generate_spoken_script(
    answer: str,
    *,
    llm_backend: Literal["openai", "ollama", "extractive"],
    cfg: ProviderConfig,
) -> str:
    """Rewrite a Markdown answer into natural spoken prose using the active backend."""
    if not answer.strip():
        return ""

    if llm_backend == "openai" and cfg.openai_api_key.strip():
        os.environ["OPENAI_API_KEY"] = cfg.openai_api_key
        tts_agent = Agent(
            name="Speech Script Agent",
            instructions=TTS_INSTRUCTIONS,
            model=cfg.openai_model,
        )
        result = asyncio.run(Runner.run(tts_agent, answer))
        script = str(result.final_output or "").strip()
        return clean_for_speech(script or answer)

    if llm_backend == "ollama":
        endpoint = cfg.ollama_base_url.rstrip("/") + "/api/chat"
        payload = {
            "model": cfg.ollama_model or DEFAULT_OLLAMA_MODEL,
            "stream": False,
            "messages": [
                {"role": "system", "content": TTS_INSTRUCTIONS},
                {"role": "user", "content": answer},
            ],
        }
        try:
            resp = httpx.post(endpoint, json=payload, timeout=60.0)
            resp.raise_for_status()
            script = resp.json().get("message", {}).get("content", "").strip()
            if script:
                return clean_for_speech(script)
        except Exception:
            pass

    return clean_for_speech(answer)
