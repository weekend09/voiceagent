"""Customer Support Voice Agent: multi-source RAG, streaming, guided flows, and local fallbacks."""

from __future__ import annotations

import time
import uuid
from typing import Any

from dotenv import load_dotenv
from qdrant_client import QdrantClient
import streamlit as st

from voice_agent.config import (
    DEFAULT_COLLECTION,
    DEFAULT_OLLAMA_MODEL,
    DEFAULT_OLLAMA_URL,
    DEFAULT_OPENAI_MODEL,
    TOP_K,
    VOICES,
    ProviderConfig,
    ResolvedBackends,
    resolve_backends,
)
from voice_agent.flows import (
    FLOWS_BY_ID,
    GUIDED_FLOWS,
    STARTER_SUGGESTIONS,
    build_flow_prompts,
    build_followup_map,
)
from voice_agent.ingestion import (
    CrawledPage,
    crawl_documentation,
    derive_source_id,
    derive_source_name,
    parse_uploaded_file,
)
from voice_agent.knowledge_base import (
    DocSource,
    KnowledgeBase,
    RetrievedHit,
    create_embedding_model,
    create_qdrant_client,
)
from voice_agent.llm import (
    generate_spoken_script,
    is_ollama_reachable,
    list_ollama_models,
    stream_rag_answer,
)
from voice_agent.speech import (
    is_local_tts_available,
    synthesize_speech,
    transcribe_audio,
)

load_dotenv()

st.set_page_config(
    page_title="Customer support voice agent",
    page_icon=":material/support_agent:",
    layout="wide",
)

CURSOR = ":primary[▍]"
Message = dict[str, Any]


def new_id() -> str:
    return uuid.uuid4().hex[:8]


@st.cache_resource(show_spinner="Loading local embedding model...")
def get_embedding_model() -> Any:
    return create_embedding_model()


@st.cache_resource(show_spinner=False)
def get_qdrant_client(
    backend: str,
    qdrant_url: str,
    qdrant_api_key: str,
    local_path: str,
) -> QdrantClient:
    return create_qdrant_client(
        backend,  # type: ignore[arg-type]
        qdrant_url=qdrant_url,
        qdrant_api_key=qdrant_api_key,
        local_path=local_path,
    )


@st.cache_data(ttl=20, show_spinner=False)
def probe_ollama(base_url: str) -> tuple[bool, list[str]]:
    if not is_ollama_reachable(base_url):
        return False, []
    return True, list_ollama_models(base_url)


@st.cache_data(ttl=60, show_spinner=False)
def probe_local_tts() -> bool:
    return is_local_tts_available()


def init_session_state() -> None:
    env_cfg = ProviderConfig.from_env()
    defaults: dict[str, Any] = {
        "chats": {},
        "chat_id": new_id(),
        "sources": {},
        "discovered_key": None,
        "pending_prompt": None,
        "retry_pending": False,
        "cfg_qdrant_mode": "auto",
        "cfg_qdrant_url": env_cfg.qdrant_url,
        "cfg_qdrant_api_key": env_cfg.qdrant_api_key,
        "cfg_qdrant_local_path": env_cfg.qdrant_local_path,
        "cfg_collection": env_cfg.collection_name,
        "cfg_crawler_mode": "auto",
        "cfg_firecrawl_key": env_cfg.firecrawl_api_key,
        "cfg_llm_mode": "auto",
        "cfg_openai_key": env_cfg.openai_api_key,
        "cfg_openai_model": DEFAULT_OPENAI_MODEL,
        "cfg_ollama_url": env_cfg.ollama_base_url or DEFAULT_OLLAMA_URL,
        "cfg_ollama_model": env_cfg.ollama_model or DEFAULT_OLLAMA_MODEL,
        "cfg_tts_mode": "auto",
        "cfg_voice": "coral",
        "cfg_enable_audio": True,
        "cfg_top_k": TOP_K,
    }
    for key, value in defaults.items():
        st.session_state.setdefault(key, value)


def current_config() -> ProviderConfig:
    s = st.session_state
    return ProviderConfig(
        qdrant_mode=s.cfg_qdrant_mode,
        qdrant_url=s.cfg_qdrant_url,
        qdrant_api_key=s.cfg_qdrant_api_key,
        qdrant_local_path=s.cfg_qdrant_local_path,
        collection_name=s.cfg_collection.strip() or DEFAULT_COLLECTION,
        crawler_mode=s.cfg_crawler_mode,
        firecrawl_api_key=s.cfg_firecrawl_key,
        llm_mode=s.cfg_llm_mode,
        openai_api_key=s.cfg_openai_key,
        openai_model=s.cfg_openai_model,
        ollama_base_url=s.cfg_ollama_url,
        ollama_model=s.cfg_ollama_model,
        tts_mode=s.cfg_tts_mode,
        voice=s.cfg_voice,
        enable_audio=s.cfg_enable_audio,
    )


def get_knowledge_base(cfg: ProviderConfig, backends: ResolvedBackends) -> KnowledgeBase:
    client = get_qdrant_client(
        backends.qdrant,
        cfg.qdrant_url,
        cfg.qdrant_api_key,
        cfg.qdrant_local_path,
    )
    embedder = get_embedding_model()
    return KnowledgeBase(client=client, embedder=embedder, collection_name=cfg.collection_name)


def sync_sources_once(kb: KnowledgeBase, backends: ResolvedBackends) -> None:
    """Discover existing sources in Qdrant when connecting or changing collection."""
    marker = (backends.qdrant, kb.collection_name, st.session_state.cfg_qdrant_url)
    if st.session_state.discovered_key == marker:
        return
    try:
        discovered = kb.discover_sources()
        if discovered:
            st.session_state.sources = discovered
        st.session_state.discovered_key = marker
    except Exception:
        # Surface connection failures during explicit actions rather than blocking initial load.
        st.session_state.discovered_key = marker


def chats() -> dict[str, list[Message]]:
    conversations: dict[str, list[Message]] = st.session_state.chats
    return conversations


def open_chat_id() -> str:
    return str(st.session_state.chat_id)


def current_messages() -> list[Message]:
    return chats().setdefault(open_chat_id(), [])


def chat_title(history: list[Message]) -> str:
    first_user = next((m for m in history if m["role"] == "user"), None)
    if first_user:
        return str(first_user["content"]).splitlines()[0][:44]
    return "New conversation"


def new_chat() -> None:
    if current_messages():
        st.session_state.chat_id = new_id()


def open_chat(target_id: str) -> None:
    st.session_state.chat_id = target_id


def trigger_retry() -> None:
    st.session_state.retry_pending = True


def thank_for_feedback(message_id: str) -> None:
    if st.session_state.get(f"feedback_{message_id}") is not None:
        st.toast("Thanks for your feedback.", icon=":material/thumb_up:")


def format_transcript(history: list[Message]) -> str:
    lines: list[str] = []
    for msg in history:
        if msg["role"] == "user":
            lines.append(f"**User:** {msg['content']}")
        else:
            lines.append(f"**Assistant:** {msg['answer']}")
            if msg.get("sources"):
                urls = "\n".join(f"- {s['url']}" for s in msg["sources"] if s.get("url"))
                if urls:
                    lines.append(f"Sources:\n{urls}")
    return "\n\n".join(lines)


def thought_for(seconds: int) -> str:
    return f"Thought for {seconds} second{'s' if seconds != 1 else ''}"


def _serialize_hits(hits: list[RetrievedHit]) -> list[dict[str, Any]]:
    return [
        {
            "source_name": h.source_name,
            "source_type": h.source_type,
            "title": h.title,
            "section": h.section,
            "url": h.url,
            "score": round(h.score, 3),
        }
        for h in hits
    ]


@st.dialog("Manage knowledge base", width="large")
def knowledge_base_dialog(cfg: ProviderConfig, backends: ResolvedBackends) -> None:
    kb = get_knowledge_base(cfg, backends)
    add_tab, upload_tab, manage_tab = st.tabs(
        ["Crawl URL", "Upload files", "Indexed sources"],
        on_change="rerun",
    )

    if add_tab.open:
        with add_tab:
            st.caption(
                f"Active crawler: **{backends.crawler}** "
                f"({'Firecrawl API' if backends.crawler == 'firecrawl' else 'Built-in same-origin HTTP crawler'})"
            )
            with st.form("add_url_form", border=False):
                doc_url = st.text_input(
                    "Documentation URL",
                    placeholder="https://docs.example.com",
                )
                with st.container(horizontal=True, vertical_alignment="bottom"):
                    source_label = st.text_input(
                        "Source label (optional)",
                        placeholder="e.g., Stripe API docs",
                    )
                    crawl_limit = st.slider("Max pages", min_value=1, max_value=50, value=15)
                submitted = st.form_submit_button(
                    "Crawl and index URL",
                    icon=":material/travel_explore:",
                    type="primary",
                )

            if submitted:
                cleaned_url = doc_url.strip()
                if not cleaned_url:
                    st.error("Enter a valid http:// or https:// documentation URL.")
                else:
                    try:
                        with st.status("Crawling and indexing documentation...", expanded=True) as status:
                            st.write(f"Crawling `{cleaned_url}` with {backends.crawler}...")
                            pages = crawl_documentation(
                                cleaned_url,
                                limit=crawl_limit,
                                crawler_backend=backends.crawler,
                                firecrawl_api_key=cfg.firecrawl_api_key,
                            )
                            if not pages:
                                status.update(label="No readable pages found", state="error")
                                st.error("No readable documentation pages were extracted from that URL.")
                            else:
                                sid = derive_source_id(cleaned_url)
                                sname = source_label.strip() or derive_source_name(cleaned_url)
                                st.write(f"Embedding {len(pages)} pages into Qdrant ({backends.qdrant})...")
                                indexed = kb.index_pages(
                                    source_id=sid,
                                    source_name=sname,
                                    origin=cleaned_url,
                                    source_type="web",
                                    crawler_used=backends.crawler,
                                    pages=pages,
                                )
                                st.session_state.sources[sid] = indexed
                                status.update(
                                    label=f"Indexed {indexed.name}: {indexed.page_count} pages, {indexed.chunk_count} chunks",
                                    state="complete",
                                )
                                st.rerun()
                    except Exception as exc:
                        st.error(f"Failed to index documentation: {exc}")

    if upload_tab.open:
        with upload_tab:
            st.caption("Upload Markdown, text, HTML, or JSON docs directly into the vector store.")
            with st.form("upload_docs_form", border=False):
                files = st.file_uploader(
                    "Documentation files",
                    type=["md", "txt", "rst", "html", "htm", "json"],
                    accept_multiple_files=True,
                )
                bundle_name = st.text_input(
                    "Source group label (optional)",
                    placeholder="e.g., Internal runbooks",
                )
                uploaded_submit = st.form_submit_button(
                    "Index uploaded files",
                    icon=":material/upload_file:",
                    type="primary",
                )

            if uploaded_submit:
                if not files:
                    st.error("Select at least one documentation file to upload.")
                else:
                    try:
                        pages: list[CrawledPage] = []
                        for f in files:
                            page = parse_uploaded_file(f.name, f.getvalue())
                            if page is not None:
                                pages.append(page)
                        if not pages:
                            st.error("The uploaded files did not contain readable text.")
                        else:
                            group_key = "upload://" + (
                                bundle_name.strip() or ", ".join(f.name for f in files[:2])
                            )
                            sid = derive_source_id(group_key)
                            sname = bundle_name.strip() or (
                                files[0].name if len(files) == 1 else f"{files[0].name} (+{len(files) - 1})"
                            )
                            with st.spinner("Embedding uploaded files..."):
                                indexed = kb.index_pages(
                                    source_id=sid,
                                    source_name=sname,
                                    origin=group_key,
                                    source_type="file",
                                    crawler_used="upload",
                                    pages=pages,
                                )
                            st.session_state.sources[sid] = indexed
                            st.rerun()
                    except Exception as exc:
                        st.error(f"Failed to index uploaded files: {exc}")

    if manage_tab.open:
        with manage_tab:
            sources: dict[str, DocSource] = st.session_state.sources
            if not sources:
                st.caption("No documentation sources indexed yet. Crawl a URL or upload files first.")
            else:
                for sid, src in list(sources.items()):
                    with st.container(border=True):
                        with st.container(horizontal=True, horizontal_alignment="distribute", vertical_alignment="center"):
                            with st.container(gap=None):
                                st.markdown(f"**{src.name}**")
                                st.caption(
                                    f"{src.source_type.upper()} · {src.page_count} pages · "
                                    f"{src.chunk_count} chunks · {src.crawler_used} · {src.indexed_at}"
                                )
                            if st.button(
                                "",
                                icon=":material/delete:",
                                key=f"del_src_{sid}",
                                help=f"Remove {src.name}",
                                type="tertiary",
                            ):
                                kb.remove_source(sid)
                                st.session_state.sources.pop(sid, None)
                                st.rerun()
                if st.button("Rebuild empty collection", icon=":material/restart_alt:"):
                    kb.rebuild_collection()
                    st.session_state.sources = {}
                    st.rerun()


@st.dialog("Guided support flow", width="medium")
def guided_flow_dialog() -> None:
    st.caption("Choose a support workflow to gather context and generate a grounded resolution.")
    flow_options = {flow.id: f"{flow.icon} {flow.title}" for flow in GUIDED_FLOWS}
    selected_id = st.segmented_control(
        "Support workflow",
        options=list(flow_options.keys()),
        format_func=lambda fid: flow_options[fid],
        default=GUIDED_FLOWS[0].id,
        key="guided_flow_picker",
    )
    if not selected_id:
        selected_id = GUIDED_FLOWS[0].id
    flow = FLOWS_BY_ID[selected_id]
    st.caption(flow.description)

    values: dict[str, str] = {}
    with st.form(f"guided_flow_form_{flow.id}"):
        for field in flow.fields:
            if field.kind == "segmented":
                chosen = st.segmented_control(
                    field.label,
                    options=list(field.options),
                    default=field.options[0],
                    key=f"flow_{flow.id}_{field.key}",
                )
                values[field.key] = str(chosen or field.options[0])
            else:
                values[field.key] = st.text_input(
                    field.label,
                    placeholder=field.placeholder,
                    key=f"flow_{flow.id}_{field.key}",
                )
        run_flow = st.form_submit_button(
            "Run guided diagnosis",
            icon=":material/play_arrow:",
            type="primary",
            width="stretch",
        )

    if run_flow:
        missing = [
            f.label
            for f in flow.fields
            if f.required and not values.get(f.key, "").strip()
        ]
        if missing:
            st.error("Please fill in: " + ", ".join(missing))
        else:
            display_prompt, search_query = build_flow_prompts(flow.id, values)
            st.session_state.pending_prompt = {
                "display": display_prompt,
                "search": search_query,
            }
            st.rerun()


def render_sidebar(cfg: ProviderConfig, backends: ResolvedBackends, ollama_models: list[str]) -> None:
    with st.sidebar:
        st.button(
            "New chat",
            icon=":material/edit_square:",
            width="stretch",
            on_click=new_chat,
        )

        recent = [(cid, c) for cid, c in reversed(chats().items()) if c]
        if recent:
            with st.container(gap="xsmall"):
                st.caption("Recent")
                with st.container(gap=None):
                    for cid, chat in recent:
                        label = chat_title(chat)
                        st.button(
                            f"**{label}**" if cid == open_chat_id() else label,
                            type="tertiary",
                            wrap=False,
                            key=f"chat_{cid}",
                            on_click=open_chat,
                            args=(cid,),
                        )

        with st.container(border=True):
            st.markdown("**Knowledge base**")
            src_count = len(st.session_state.sources)
            chunk_count = sum(s.chunk_count for s in st.session_state.sources.values())
            st.caption(f"{src_count} source(s) · {chunk_count} chunks · Qdrant: {backends.qdrant}")
            if st.button(
                "Manage sources",
                icon=":material/library_books:",
                width="stretch",
                key="sidebar_manage_kb",
            ):
                knowledge_base_dialog(cfg, backends)

        with st.expander("Providers & voice", icon=":material/tune:", expanded=False):
            st.caption("Leave cloud keys blank to use local Qdrant, built-in crawler, or Ollama.")
            st.segmented_control(
                "Qdrant backend",
                ["auto", "cloud", "local", "memory"],
                key="cfg_qdrant_mode",
            )
            st.text_input("Qdrant URL", type="password", key="cfg_qdrant_url")
            st.text_input("Qdrant API key", type="password", key="cfg_qdrant_api_key")
            st.text_input("Collection name", key="cfg_collection")

            st.segmented_control(
                "Crawler",
                ["auto", "firecrawl", "builtin"],
                key="cfg_crawler_mode",
            )
            st.text_input("Firecrawl API key", type="password", key="cfg_firecrawl_key")

            st.segmented_control(
                "LLM backend",
                ["auto", "openai", "ollama", "extractive"],
                key="cfg_llm_mode",
            )
            st.text_input("OpenAI API key", type="password", key="cfg_openai_key")
            st.text_input("Ollama URL", key="cfg_ollama_url")
            if ollama_models:
                if st.session_state.cfg_ollama_model not in ollama_models:
                    st.session_state.cfg_ollama_model = ollama_models[0]
                st.selectbox("Ollama model", ollama_models, key="cfg_ollama_model")
            else:
                st.text_input("Ollama model", key="cfg_ollama_model")

            st.slider("Retrieved chunks (top K)", min_value=1, max_value=8, key="cfg_top_k")

            st.toggle("Enable audio reply", key="cfg_enable_audio")
            st.segmented_control(
                "TTS backend",
                ["auto", "openai", "local", "script_only"],
                key="cfg_tts_mode",
            )
            st.selectbox("OpenAI voice", VOICES, key="cfg_voice")

        with st.container(gap="xsmall"):
            st.caption("Active pipeline")
            with st.container(horizontal=True):
                st.badge(f"LLM: {backends.llm}", icon=":material/smart_toy:", color="blue")
                st.badge(f"DB: {backends.qdrant}", icon=":material/database:", color="green")
                st.badge(f"TTS: {backends.tts}", icon=":material/record_voice_over:", color="violet")


def render_assistant_message(msg: Message) -> None:
    with st.chat_message("assistant"):
        if steps := msg.get("steps"):
            with st.status(thought_for(msg.get("seconds", 1)), type="compact", state="complete"):
                for step in steps:
                    with st.status(step["label"], type="step", state="complete"):
                        st.markdown(step["detail"])

        st.markdown(msg["answer"])

        if msg.get("audio_bytes"):
            with st.container(horizontal=True, vertical_alignment="center"):
                st.audio(
                    msg["audio_bytes"],
                    format=msg.get("audio_format", "audio/mp3"),
                    alt=f"Spoken support answer in {msg.get('voice', 'default')} voice",
                )
                ext = "wav" if msg.get("audio_format") == "audio/wav" else "mp3"
                st.download_button(
                    "Download audio",
                    data=msg["audio_bytes"],
                    file_name=f"support_reply_{msg['id']}.{ext}",
                    mime=msg.get("audio_format", "audio/mp3"),
                    icon=":material/download:",
                    key=f"dl_audio_{msg['id']}",
                )
        elif msg.get("audio_note"):
            st.caption(msg["audio_note"])

        if msg.get("spoken_script"):
            with st.expander("Spoken script transcript", icon=":material/subtitles:"):
                st.write(msg["spoken_script"])

        if sources := msg.get("sources"):
            with st.expander(f"Sources ({len(sources)})", icon=":material/article:"):
                for src in sources:
                    section = f" · {src['section']}" if src.get("section") else ""
                    title = src.get("title") or src.get("source_name") or "Documentation"
                    st.markdown(
                        f"- **{title}** (`{src.get('source_name', 'kb')}`{section}) — "
                        f"score `{src.get('score', 0.0):.2f}` · {src.get('url', '')}"
                    )

        st.feedback(
            "thumbs",
            key=f"feedback_{msg['id']}",
            persist_state="session",
            on_change=thank_for_feedback,
            args=(msg["id"],),
        )


def run_turn(
    display_prompt: str,
    search_query: str,
    history: list[Message],
    *,
    kb: KnowledgeBase,
    cfg: ProviderConfig,
    backends: ResolvedBackends,
    selected_source_ids: list[str] | None,
    selected_source_types: list[str] | None,
) -> Message:
    message_id = new_id()
    started = time.monotonic()
    steps: list[dict[str, str]] = []
    followups: list[str] = []

    with st.chat_message("assistant"):
        thinking = st.status(":shimmer[Thinking]", type="compact", expanded=True)

        # Step 1: Retrieve matching chunks with metadata filters
        search_step = thinking.status(":shimmer[Searching documentation]", type="step", expanded=True)
        hits = kb.search(
            search_query,
            top_k=st.session_state.cfg_top_k,
            source_ids=selected_source_ids,
            source_types=selected_source_types,
        )
        filter_desc = (
            f"{len(selected_source_ids)} source filter(s)"
            if selected_source_ids
            else "all indexed sources"
        )
        hit_summary = f"Retrieved **{len(hits)}** chunks from {filter_desc}."
        if hits:
            hit_summary += "\n\n" + "\n".join(
                f"- `{h.source_name}` ({h.section or h.title or 'doc'}) — {h.score:.2f}"
                for h in hits
            )
        search_step.markdown(hit_summary)
        search_step.update(label=f"Searched documentation ({len(hits)} hits)", state="complete")
        steps.append({"label": f"Searched documentation ({len(hits)} hits)", "detail": hit_summary})

        # Step 2: Stream grounded answer tokens
        gen_step = thinking.status(f":shimmer[Generating answer ({backends.llm})]", type="step", expanded=True)
        answer = st.write_stream(
            stream_rag_answer(
                display_prompt,
                hits,
                history[:-1],
                llm_backend=backends.llm,
                cfg=cfg,
                followups_out=followups,
            ),
            cursor=CURSOR,
        )
        answer_text = answer if isinstance(answer, str) else "".join(str(x) for x in answer)
        gen_detail = f"Streamed response using **{backends.llm}** backend."
        gen_step.markdown(gen_detail)
        gen_step.update(label=f"Generated answer ({backends.llm})", state="complete")
        steps.append({"label": f"Generated answer ({backends.llm})", "detail": gen_detail})

        # Step 3: Rewrite to speakable script and synthesize audio
        voice_step = thinking.status(f":shimmer[Preparing spoken reply ({backends.tts})]", type="step", expanded=True)
        spoken_script = generate_spoken_script(answer_text, llm_backend=backends.llm, cfg=cfg)
        audio_res = synthesize_speech(
            spoken_script,
            tts_backend=backends.tts,
            openai_api_key=cfg.openai_api_key,
            voice=cfg.voice,
        )
        voice_detail = (
            f"Prepared script ({len(spoken_script)} chars) via **{audio_res.backend}**."
            + (f" {audio_res.note}" if audio_res.note else "")
        )
        voice_step.markdown(voice_detail)
        voice_step.update(label=f"Prepared spoken reply ({audio_res.backend})", state="complete")
        steps.append({"label": f"Prepared spoken reply ({audio_res.backend})", "detail": voice_detail})

        seconds = max(1, round(time.monotonic() - started))
        thinking.update(label=thought_for(seconds), state="complete", expanded=False)

    return {
        "role": "assistant",
        "id": message_id,
        "answer": answer_text,
        "spoken_script": spoken_script,
        "audio_bytes": audio_res.audio_bytes,
        "audio_format": audio_res.audio_format,
        "audio_note": audio_res.note,
        "voice": cfg.voice,
        "sources": _serialize_hits(hits),
        "steps": steps,
        "seconds": seconds,
        "followups": build_followup_map(followups),
    }


# ---------- app flow ----------

init_session_state()
cfg = current_config()
ollama_ok, ollama_models = probe_ollama(cfg.ollama_base_url)
local_tts_ok = probe_local_tts()
backends = resolve_backends(
    cfg,
    ollama_available=ollama_ok,
    local_tts_available=local_tts_ok,
)
kb = get_knowledge_base(cfg, backends)
sync_sources_once(kb, backends)

render_sidebar(cfg, backends, ollama_models)

history = current_messages()

# Header toolbar
with st.container(horizontal=True, horizontal_alignment="distribute", vertical_alignment="center"):
    with st.container(gap=None):
        st.title("Customer support voice agent", anchor=False)
        st.caption(
            f"Multi-source RAG with streaming answers, guided flows, and voice playback "
            f"(LLM: {backends.llm}, DB: {backends.qdrant}, TTS: {backends.tts})"
        )
    with st.container(horizontal=True, vertical_alignment="center"):
        if st.button("Guided flow", icon=":material/route:", key="hdr_guided_flow"):
            guided_flow_dialog()
        if st.button("Add docs", icon=":material/add_link:", key="hdr_add_docs"):
            knowledge_base_dialog(cfg, backends)
        if history:
            st.download_button(
                "",
                data=format_transcript(history),
                file_name="support_transcript.md",
                mime="text/markdown",
                icon=":material/download:",
                type="tertiary",
                help="Download conversation transcript",
                key="hdr_download_transcript",
            )

# Metadata source filter bar (when sources are indexed)
selected_source_ids: list[str] | None = None
selected_source_types: list[str] | None = None
sources_map: dict[str, DocSource] = st.session_state.sources
if sources_map:
    with st.container(horizontal=True, vertical_alignment="center"):
        source_ids = list(sources_map.keys())
        picked_sources = st.pills(
            "Filter documentation sources",
            options=source_ids,
            format_func=lambda sid: f"{sources_map[sid].name} ({sources_map[sid].chunk_count})",
            selection_mode="multi",
            key="filter_source_ids",
        )
        type_filter = st.segmented_control(
            "Source type",
            options=["All", "Web", "Files"],
            default="All",
            key="filter_source_type",
        )
        if picked_sources:
            selected_source_ids = list(picked_sources)
        if type_filter == "Web":
            selected_source_types = ["web"]
        elif type_filter == "Files":
            selected_source_types = ["file"]

# Bottom slots: follow-ups sit directly above chat input
followup_slot = st.bottom.empty()
submission = st.chat_input(
    "Ask a question about your docs, or record voice...",
    submit_mode="stop",
    accept_audio=True,
    key="chat_input",
)

latest = history[-1] if history else None
followups: dict[str, str] = latest.get("followups", {}) if latest else {}
retrying = (
    bool(st.session_state.pop("retry_pending", False))
    and latest is not None
    and latest["role"] == "user"
)

display_prompt: str | None = None
search_query: str | None = None

if pending := st.session_state.pop("pending_prompt", None):
    display_prompt = pending["display"]
    search_query = pending["search"]
elif retrying and latest is not None:
    display_prompt = str(latest["content"])
    search_query = display_prompt
elif submission:
    if isinstance(submission, str):
        text = submission.strip()
        if text:
            display_prompt = text
            search_query = text
    else:
        text = (submission.text or "").strip()
        audio_clip = getattr(submission, "audio", None)
        if audio_clip and not text:
            try:
                with st.spinner("Transcribing voice question..."):
                    text = transcribe_audio(audio_clip, openai_api_key=cfg.openai_api_key)
            except Exception as exc:
                st.error(f"Voice transcription unavailable: {exc}")
        if text:
            display_prompt = text
            search_query = text

# Check starter suggestions or follow-up pills when no manual prompt was submitted
suggestion_key = f"starter_{open_chat_id()}"
if display_prompt is None and not history and (picked := st.session_state.get(suggestion_key)):
    display_prompt = STARTER_SUGGESTIONS[picked]
    search_query = display_prompt

if display_prompt is None and latest and followups:
    followup_key = f"followup_{latest['id']}"
    if picked := st.session_state.get(followup_key):
        display_prompt = followups[picked]
        search_query = display_prompt
    else:
        with followup_slot.container():
            st.pills(
                "Suggested follow-ups",
                options=list(followups.keys()),
                label_visibility="collapsed",
                wrap=False,
                key=followup_key,
            )

# Render empty state or message history
if not history and display_prompt is None:
    st.space("medium")
    with st.container(border=True):
        st.subheader("Welcome to your documentation support desk", anchor=False)
        if not sources_map:
            st.markdown(
                "No documentation sources are indexed yet. Click **Add docs** above to crawl a URL "
                "or upload Markdown/text files — works with Qdrant Cloud or local Qdrant."
            )
        else:
            st.markdown(
                "Ask a question below, launch a **Guided flow** for structured troubleshooting, "
                "or try one of these starting prompts:"
            )
        st.pills(
            "Starter prompts",
            options=list(STARTER_SUGGESTIONS.keys()),
            label_visibility="collapsed",
            key=suggestion_key,
        )
elif history:
    for msg in history:
        if msg["role"] == "user":
            with st.chat_message("user"):
                st.markdown(msg["content"])
        else:
            render_assistant_message(msg)

    if history[-1]["role"] == "user" and display_prompt is None:
        with st.chat_message("assistant"):
            with st.container(horizontal=True, vertical_alignment="center"):
                st.caption("This response was interrupted.")
                st.button(
                    "Try again",
                    icon=":material/refresh:",
                    type="tertiary",
                    on_click=trigger_retry,
                )

# Execute active turn
if display_prompt is not None and search_query is not None:
    chats()[open_chat_id()] = chats().pop(open_chat_id())
    if not retrying:
        history.append({"role": "user", "id": new_id(), "content": display_prompt})
        with st.chat_message("user"):
            st.markdown(display_prompt)

    try:
        assistant_msg = run_turn(
            display_prompt,
            search_query,
            history,
            kb=kb,
            cfg=cfg,
            backends=backends,
            selected_source_ids=selected_source_ids,
            selected_source_types=selected_source_types,
        )
        history.append(assistant_msg)
        st.rerun()
    except Exception as exc:
        st.error(f"Could not complete the support response: {exc}")
