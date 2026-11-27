# NovaCart RAG Customer Support Bot (MVP)

A retrieval-augmented generation (RAG) chatbot that answers customer support
questions using the `NovaCart.txt` knowledge base. Runs fully offline against
local models served by Ollama.

## Stack

- **Embeddings:** `nomic-embed-text` (768-dim) via Ollama
- **Generation:** `dolphin-llama3:8b` via Ollama
- **Backend:** FastAPI + uvicorn
- **UI:** self-contained HTML page served by FastAPI (no build step)
- **Vector store:** in-memory numpy cosine similarity, persisted to `index.json`

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Ollama must be running on `localhost:11434` with `nomic-embed-text`,
`dolphin-llama3:8b`, and `NovaCart.txt` present in the project root.

## Run

```bash
uvicorn main:app --reload
```

Open http://localhost:8000 and chat.

On first start the vector index is built automatically and saved to
`index.json`. To force a rebuild after editing the knowledge base:

```bash
python build_index.py
```

## How it works

1. `NovaCart.txt` is parsed into 32 chunks by its `##`/`###` headings
   (`bot/ingest.py`).
2. Each chunk is embedded with `nomic-embed-text` and stored with cosine
   normalization in `index.json`.
3. A user question is embedded and matched against the index (cosine
   similarity, top-4).
4. The top chunks are injected into a system prompt that hard-codes the
   knowledge base's own support rules (sections 17 & 18: never invent
   policies, never request credentials, mention the relevant policy).
5. `dolphin-llama3:8b` generates the answer, and the matched section names are
   returned as cited sources.

If no chunk scores above the similarity threshold (0.40), the bot replies that
the available information does not specify an answer instead of hallucinating.

## Testing

```bash
python smoke_test.py
```

Runs the five example scenarios from the knowledge base end to end.

## Configuration

Tunables live in `bot/rag.py`: `TOP_K`, `SCORE_THRESHOLD`, `TEMPERATURE`, plus
the `EMBED_MODEL` / `LLM_MODEL` names.

## Notes / limitations

- `tanaya:latest` exists locally but is a persona-locked model and is not used.
- The 0.40 similarity threshold and top-4 are starting points; tune if
  retrieval quality needs adjusting.
- Answers that state investigation steps (order number, transaction ID, etc.)
  are grounded in the knowledge base's escalation rules.