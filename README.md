# Customer Support Voice Agent

Crawls a documentation site, indexes it in Qdrant, and answers questions with text plus a spoken reply.

## Run
```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env        # optional: pre-fill the sidebar fields
streamlit run customer_support_voice_agent.py
```
Then enter your keys and a docs URL in the sidebar, click **Initialize System**, and ask a question.

## Flow
1. Firecrawl crawls the docs -> pages are split into overlapping chunks -> FastEmbed vectors -> Qdrant
2. A question is embedded, the top 3 chunks are retrieved, and GPT-4o answers using them plus the last 3 turns
3. A second GPT-4o agent rewrites the answer as a speakable script (no markdown, URLs or code)
4. gpt-4o-mini-tts reads it in the selected voice; the mp3 can be played or downloaded

## Changes from the tutorial
- Stubs filled in: crawling, chunking, batched embeddings, context building, error handling
- Pages are chunked, not embedded whole, so retrieval is more precise
- The speech-script agent runs on `gpt-4o`; `gpt-4o-mini-tts` is a speech model and can't power a chat agent
- Conversation memory (last 3 turns) so follow-up questions work
- The query runs from a form and results are kept in session state, so clicking Download no longer re-runs it
- Audio is held in memory instead of temp files; sources are shown; re-initializing rebuilds the collection

## Next ideas
Streaming responses, multiple doc sources with metadata filters, guided support flows, a local-model fallback.
