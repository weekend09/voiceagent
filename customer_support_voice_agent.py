"""Customer Support Voice Agent: crawl docs -> Qdrant -> GPT-4o answer -> spoken reply."""

import asyncio
import hashlib
import os
import uuid
from typing import Any, Dict, List

import streamlit as st
from agents import Agent, Runner
from dotenv import load_dotenv
from fastembed import TextEmbedding
from firecrawl import FirecrawlApp
from openai import AsyncOpenAI
from qdrant_client import QdrantClient
from qdrant_client.http import models
from qdrant_client.http.models import Distance, VectorParams

load_dotenv()

VOICES = ["alloy", "ash", "ballad", "coral", "echo", "fable", "onyx", "nova", "sage", "shimmer", "verse"]
TTS_MODEL = "gpt-4o-mini-tts"
DELIVERY_STYLE = "Speak like a friendly, calm support specialist. Moderate pace, brief pauses between steps."
CHUNK_SIZE, CHUNK_OVERLAP, TOP_K, HISTORY_TURNS = 1200, 150, 3, 3

PROCESSOR_INSTRUCTIONS = """You are a helpful customer support assistant for a product's documentation.
Answer ONLY from the documentation excerpts provided. If they do not contain the answer, say so
plainly and suggest what the user could check next. Be accurate, concise and well structured.
Use the earlier conversation to resolve follow-up questions."""

TTS_INSTRUCTIONS = """Rewrite the support answer so it sounds natural when read aloud.
Remove markdown, code blocks, URLs and symbols. Describe code or commands in words, or say
that they are shown on screen. Use short sentences, spell out abbreviations where helpful,
and keep every fact unchanged. Return only the spoken script."""


# ---------- state & sidebar ----------

def init_session_state() -> None:
    defaults = {
        "setup_complete": False,
        "qdrant_url": os.getenv("QDRANT_URL", ""),
        "qdrant_api_key": os.getenv("QDRANT_API_KEY", ""),
        "firecrawl_api_key": os.getenv("FIRECRAWL_API_KEY", ""),
        "openai_api_key": os.getenv("OPENAI_API_KEY", ""),
        "doc_url": "",
        "crawl_limit": 25,
        "client": None,
        "embedding_model": None,
        "collection_name": None,
        "processor_agent": None,
        "tts_agent": None,
        "selected_voice": "coral",
        "history": [],  # list of {"question", "answer", "audio", "sources", "voice"}
    }
    for key, value in defaults.items():
        st.session_state.setdefault(key, value)


def sidebar_config() -> bool:
    """Render the sidebar. Returns True when 'Initialize System' is clicked."""
    with st.sidebar:
        st.title("🔑 Configuration")
        s = st.session_state
        s.qdrant_url = st.text_input("Qdrant URL", value=s.qdrant_url, type="password")
        s.qdrant_api_key = st.text_input("Qdrant API Key", value=s.qdrant_api_key, type="password")
        s.firecrawl_api_key = st.text_input("Firecrawl API Key", value=s.firecrawl_api_key, type="password")
        s.openai_api_key = st.text_input("OpenAI API Key", value=s.openai_api_key, type="password")

        st.markdown("---")
        s.doc_url = st.text_input("Documentation URL", value=s.doc_url, placeholder="https://docs.example.com")
        s.crawl_limit = st.slider("Max pages to crawl", 5, 100, s.crawl_limit, step=5)

        st.markdown("---")
        st.markdown("### 🎤 Voice Settings")
        s.selected_voice = st.selectbox("Select Voice", VOICES, index=VOICES.index(s.selected_voice))

        st.markdown("---")
        return st.button("🚀 Initialize System", use_container_width=True)


# ---------- knowledge base ----------

def _get(obj: Any, *names: str, default: Any = None) -> Any:
    """Read a field from either a dict (firecrawl v1) or an object (firecrawl v2)."""
    for name in names:
        value = obj.get(name) if isinstance(obj, dict) else getattr(obj, name, None)
        if value:
            return value
    return default


def crawl_documentation(api_key: str, url: str, limit: int = 25) -> List[Dict[str, Any]]:
    app = FirecrawlApp(api_key=api_key)
    if hasattr(app, "crawl"):  # firecrawl-py >= 2
        result = app.crawl(url, limit=limit, scrape_options={"formats": ["markdown"]})
    else:  # firecrawl-py 1.x
        result = app.crawl_url(url, params={"limit": limit, "scrapeOptions": {"formats": ["markdown"]}})

    pages = []
    for doc in _get(result, "data", default=[]):
        content = _get(doc, "markdown", default="")
        meta = _get(doc, "metadata", default={})
        page_url = _get(meta, "sourceURL", "source_url", "url", default=url)
        if content and content.strip():
            pages.append({"url": page_url, "title": _get(meta, "title", default=""), "content": content})
    return pages


def chunk_text(text: str, size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> List[str]:
    """Paragraph-aware chunking with a small character overlap between chunks."""
    chunks, current = [], ""
    for para in (p.strip() for p in text.split("\n\n")):
        if not para:
            continue
        if current and len(current) + len(para) + 2 > size:
            chunks.append(current)
            current = current[-overlap:] + "\n\n" + para
        else:
            current = f"{current}\n\n{para}" if current else para
        while len(current) > size * 1.5:  # very long paragraph: hard split
            chunks.append(current[:size])
            current = current[size - overlap:]
    if current.strip():
        chunks.append(current)
    return chunks


def setup_qdrant_collection(qdrant_url: str, qdrant_api_key: str, collection_name: str):
    client = QdrantClient(url=qdrant_url, api_key=qdrant_api_key)
    embedding_model = TextEmbedding()
    dim = len(list(embedding_model.embed(["test"]))[0])
    if client.collection_exists(collection_name):  # re-index from scratch to avoid stale pages
        client.delete_collection(collection_name)
    client.create_collection(
        collection_name=collection_name,
        vectors_config=VectorParams(size=dim, distance=Distance.COSINE),
    )
    return client, embedding_model


def store_embeddings(client, embedding_model, pages, collection_name, batch_size: int = 64) -> int:
    records = []
    for page in pages:
        for i, chunk in enumerate(chunk_text(page["content"])):
            records.append({"content": chunk, "url": page["url"], "title": page["title"], "chunk": i})

    for start in range(0, len(records), batch_size):
        batch = records[start:start + batch_size]
        vectors = list(embedding_model.embed([r["content"] for r in batch]))
        client.upsert(
            collection_name=collection_name,
            points=[
                models.PointStruct(id=str(uuid.uuid4()), vector=v.tolist(), payload=r)
                for v, r in zip(vectors, batch)
            ],
        )
    return len(records)


# ---------- agents ----------

def setup_agents(openai_api_key: str):
    os.environ["OPENAI_API_KEY"] = openai_api_key
    processor_agent = Agent(name="Documentation Processor", instructions=PROCESSOR_INSTRUCTIONS, model="gpt-4o")
    # gpt-4o-mini-tts is a speech model, not a chat model, so the speech-script agent runs on gpt-4o.
    tts_agent = Agent(name="Speech Script Agent", instructions=TTS_INSTRUCTIONS, model="gpt-4o")
    return processor_agent, tts_agent


# ---------- query pipeline ----------

def _history_block(history: List[Dict[str, Any]]) -> str:
    turns = history[-HISTORY_TURNS:]
    if not turns:
        return ""
    lines = [f"User: {t['question']}\nAssistant: {t['answer']}" for t in turns]
    return "Earlier conversation:\n" + "\n\n".join(lines) + "\n\n"


async def process_query(query, client, embedding_model, processor_agent, tts_agent,
                        collection_name, openai_api_key, voice, history) -> Dict[str, Any]:
    try:
        query_vec = list(embedding_model.embed([query]))[0]
        response = client.query_points(
            collection_name=collection_name, query=query_vec.tolist(), limit=TOP_K, with_payload=True
        )
        hits = response.points

        sources, excerpts = [], []
        for n, hit in enumerate(hits, 1):
            payload = hit.payload or {}
            excerpts.append(f"[Excerpt {n}] ({payload.get('url', '')})\n{payload.get('content', '')}")
            if payload.get("url") and payload["url"] not in sources:
                sources.append(payload["url"])

        context = (
            f"{_history_block(history)}Documentation excerpts:\n\n" + "\n\n".join(excerpts)
            + f"\n\nCustomer question: {query}"
        )

        answer = (await Runner.run(processor_agent, context)).final_output
        spoken = (await Runner.run(tts_agent, answer)).final_output

        speech = await AsyncOpenAI(api_key=openai_api_key).audio.speech.create(
            model=TTS_MODEL, voice=voice, input=spoken[:4000],
            instructions=DELIVERY_STYLE, response_format="mp3",
        )
        return {"status": "success", "answer": answer, "audio": speech.content, "sources": sources}
    except Exception as exc:  # surface any API/network error in the UI
        return {"status": "error", "error": str(exc)}


# ---------- UI ----------

def initialize_system() -> None:
    s = st.session_state
    missing = [n for n, v in [("Qdrant URL", s.qdrant_url), ("Qdrant API key", s.qdrant_api_key),
                              ("Firecrawl API key", s.firecrawl_api_key), ("OpenAI API key", s.openai_api_key),
                              ("Documentation URL", s.doc_url)] if not v.strip()]
    if missing:
        st.sidebar.error("Missing: " + ", ".join(missing))
        return

    collection = "docs_" + hashlib.md5(s.doc_url.encode()).hexdigest()[:10]
    try:
        with st.status("Initializing...", expanded=True) as status:
            st.write("Connecting to Qdrant...")
            client, model = setup_qdrant_collection(s.qdrant_url, s.qdrant_api_key, collection)
            st.write("Crawling documentation with Firecrawl...")
            pages = crawl_documentation(s.firecrawl_api_key, s.doc_url, s.crawl_limit)
            if not pages:
                status.update(label="No content found", state="error")
                st.error("The crawl returned no pages. Check the URL and your Firecrawl key.")
                return
            st.write(f"Embedding {len(pages)} pages...")
            count = store_embeddings(client, model, pages, collection)
            s.processor_agent, s.tts_agent = setup_agents(s.openai_api_key)
            s.client, s.embedding_model, s.collection_name = client, model, collection
            s.setup_complete, s.history = True, []
            status.update(label=f"Ready: {len(pages)} pages, {count} chunks indexed", state="complete")
    except Exception as exc:
        st.error(f"Initialization failed: {exc}")


def render_turn(turn: Dict[str, Any], idx: int) -> None:
    st.markdown("### Response")
    st.write(turn["answer"])
    st.markdown(f"### 🔊 Audio Response (Voice: {turn['voice']})")
    st.audio(turn["audio"], format="audio/mp3")
    st.download_button("📥 Download Audio Response", data=turn["audio"],
                       file_name=f"voice_response_{turn['voice']}_{idx}.mp3", mime="audio/mp3", key=f"dl_{idx}")
    if turn["sources"]:
        st.markdown("**Sources**")
        for url in turn["sources"]:
            st.markdown(f"- {url}")


def run_streamlit() -> None:
    st.set_page_config(page_title="Customer Support Voice Agent", page_icon="🎙️", layout="wide")
    init_session_state()
    if sidebar_config():
        initialize_system()

    st.title("🎙️ Customer Support Voice Agent")
    st.markdown(
        "Get voice-powered answers to your documentation questions:\n"
        "1. Add your API keys and documentation URL in the sidebar, then click **Initialize System**\n"
        "2. Ask a question below and get a text answer, sources and a spoken reply"
    )
    s = st.session_state

    with st.form("ask", clear_on_submit=True):
        query = st.text_input("What would you like to know about the documentation?",
                              placeholder="e.g., How do I authenticate API requests?",
                              disabled=not s.setup_complete)
        asked = st.form_submit_button("Ask", disabled=not s.setup_complete)

    if asked and query.strip():
        with st.spinner("Searching docs and recording the answer..."):
            result = asyncio.run(process_query(
                query.strip(), s.client, s.embedding_model, s.processor_agent, s.tts_agent,
                s.collection_name, s.openai_api_key, s.selected_voice, s.history))
        if result["status"] == "success":
            s.history.append({"question": query.strip(), "voice": s.selected_voice, **{
                k: result[k] for k in ("answer", "audio", "sources")}})
        else:
            st.error(f"Something went wrong: {result['error']}")

    if s.history:
        latest = s.history[-1]
        st.markdown(f"**You asked:** {latest['question']}")
        render_turn(latest, len(s.history) - 1)
        if len(s.history) > 1:
            st.markdown("---")
            with st.expander("Earlier questions"):
                for i, turn in reversed(list(enumerate(s.history[:-1]))):
                    st.markdown(f"**Q{i + 1}: {turn['question']}**")
                    render_turn(turn, i)
        if st.button("🧹 Clear conversation"):
            s.history = []
            st.rerun()


if __name__ == "__main__":
    run_streamlit()
