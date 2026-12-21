# Customer Support Voice Agent

Multi-source documentation support assistant with streaming answers, metadata-filtered Qdrant retrieval, guided support flows, voice playback/input, and local-model fallbacks.

## Run
```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env        # optional: pre-fill API keys or local Ollama settings
streamlit run customer_support_voice_agent.py
```

Open **Add docs** to crawl a documentation URL (Firecrawl or built-in HTTP crawler) or upload local Markdown/text/HTML/JSON files, then ask a question or launch a **Guided flow**.

## Features & Architecture
- **Streaming responses** (`voice_agent/llm.py`): Streams grounded Markdown answers token-by-token via `openai-agents` (`Runner.run_streamed`) or local Ollama (`/api/chat`) into `st.write_stream`, with live `st.status` tool-step timelines.
- **Multiple doc sources with metadata filters** (`voice_agent/ingestion.py`, `voice_agent/knowledge_base.py`): Heading-aware Markdown chunking (`section` breadcrumbs) indexed into Qdrant with `source_id`, `source_name`, and `source_type` keyword filters. Sources can be added, uploaded, filtered, or removed individually without wiping the whole collection.
- **Guided support flows** (`voice_agent/flows.py`): Interactive diagnostic workflows (*Onboarding & setup*, *Troubleshoot an error*, *Auth & configuration check*, *Feature walkthrough*) plus contextual follow-up suggestion pills after every answer.
- **Voice input & spoken replies** (`voice_agent/speech.py`): Rewrites answers into natural speakable scripts, synthesizes MP3 via `gpt-4o-mini-tts` (with local Windows SAPI WAV or script-only fallback), shows an accessible transcript, and supports voice dictation in `st.chat_input`.
- **Primary + local fallback backends** (`voice_agent/config.py`):
  - **Vector DB**: Qdrant Cloud (primary) -> local disk Qdrant (`./.qdrant_local`) or in-memory
  - **Crawler**: Firecrawl (primary) -> built-in same-origin HTTP crawler + direct file uploads
  - **Embeddings**: Local FastEmbed (`TextEmbedding`)
  - **LLM**: OpenAI `gpt-4o` (primary) -> local Ollama -> offline extractive fallback
  - **TTS**: OpenAI `gpt-4o-mini-tts` (primary) -> local system speech / script-only fallback

## Tests
Run the unit and Streamlit `AppTest` suite from `files/`:
```bash
python -m unittest discover -s tests -v
```
