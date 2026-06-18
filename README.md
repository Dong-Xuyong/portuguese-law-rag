# Portuguese Law RAG

Prototype and production-oriented layout for semantic retrieval over Portuguese legal CSVs (Chroma + **Serafim** by default, optional BM25 hybrid; `intfloat/multilingual-e5-*` still supported with E5 `query:` / `passage:` prefixes).

## Layout

- `data/raw/` — source CSVs (see `data/raw/laws/`)
- `data/processed/` — derived tables (e.g. smoke corpora)
- `data/indexes/` — Chroma (`chroma_db/`), dense E5 index (`e5_index/`), future LightRAG (`lightrag_index/`)
- `src/` — application code (`retrieval`, `agents`, `api`, …)
- `scripts/` — CLI builders and one-off tools
- `notebooks/` — experiments (start with `01_embedding_smoke_test.ipynb`; hybrid Serafim + BM25 + rerank: `07_hybrid_serafim_bm25_rerank.ipynb`). **TRIAVE** single-case drafting is implemented in `src/ui/triave_chain.py` (used by the Gradio app); `notebooks/08_triave_single_case_chain_pdf.ipynb` stays the parity / exploratory notebook.
- `config/` — `settings.py`, `logging.yaml`, `.env.example`
- `tests/` — `pytest`
- `docs/` — architecture notes, roadmap, and optional **[Dify](https://dify.ai)** setup (`docs/dify_setup.md`)
- `deployments/` — Docker stubs and **`dify_workflow.yml`** (export from [Dify Studio](https://dify.ai); not app source code)

## Dify (optional web / workflow UI)

[Dify](https://dify.ai) runs **outside** this repo. Import or rebuild your workflow there, export it, and store the artifact in **`deployments/dify_workflow.yml`**. Full notes: **`docs/dify_setup.md`** (including **Run Dify locally** with Docker Compose). Official self-host guide: [Deploy Dify with Docker Compose](https://docs.dify.ai/getting-started/install-self-hosted/docker-compose).

## Setup

### Python (this repository)

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

Copy `config/.env.example` to `.env` at the **project root** when you add API keys.

Run Python with `PYTHONPATH` set to the repo root (or `cd` into the repo) so imports like `from src.retrieval import LawRetriever` resolve.

### Reranker: `dify-ollama-rerank-adapter`

Hybrid / two-stage retrieval that uses a **cross-encoder rerank** does not call Ollama’s plain chat API alone. It expects the separate **`dify-ollama-rerank-adapter`** project (your local clone, e.g. on the Desktop) to be running so HTTP rerank requests can reach Ollama with the right payload.

**Before** you run a notebook or script that reranks candidates:

1. Start **Ollama** locally and ensure the reranker model is pulled (see that adapter’s README; default tag is often `dengcao/Qwen3-Reranker-8B:Q5_K_M`).
2. In **another terminal**, start the adapter:

```bash
cd C:\Users\Dong\Desktop\Projects\dify-ollama-rerank-adapter
npm start
```

Leave this process running while you query. The adapter’s **default port is 11435** (`PORT` in its `server.js`). Point `RERANK_BASE_URL` / notebooks at `http://127.0.0.1:11435` unless you set `PORT` (for example `PORT=3000 npm start` if you want to match a tunnel on 3000).

### Optional: Dify (self-hosted) and ngrok

Only if you use the full Dify stack locally and want a public URL to the adapter or another service:

```bash
cd C:\Users\Dong\Desktop\Projects\dify\docker
docker compose up -d
```

```bash
# Forward the same port the adapter listens on (default 11435, or your PORT)
ngrok http 11435
```

## Common commands

```bash
# Build Chroma from a CSV (defaults to data/indexes/chroma_db)
python scripts/build_chroma_law_db.py --csv data/raw/laws/tokens_df.csv --text-column summary

# Dense E5 index (numpy + jsonl) under data/indexes/e5_index
python scripts/embed_laws.py --max-chunks 100

python scripts/search_e5_index.py -q "compensação atraso voo" -k 5

# Corpus profile for merged_laws.csv -> data/processed/merged_laws_analysis.json (for Cursor Canvas)
python scripts/profile_merged_laws.py
```

## API (optional)

```bash
pip install fastapi uvicorn
uvicorn src.api.main:app --reload --app-dir .
```

## Chat UI (Gradio)

Local browser UI over **Serafim + Chroma** (`LawRetriever`, optional BM25 hybrid when `data/indexes/chroma_db/bm25_sidecar.jsonl` exists). Rebuild the index with `scripts/build_chroma_law_db.py` after changing the embedding model so vectors match query encoding.

```bash
pip install -r requirements.txt
# From repo root (so `src` imports resolve):
python -m src.ui.chat_gradio
```

Open the printed URL (defaults to `http://127.0.0.1:7860`). The **TRIAVE** tab runs the same pipeline as `notebooks/08_triave_single_case_chain_pdf.ipynb` via `src/ui/triave_chain.py` (Markdown + PDF and a `_provenance.json` next to each export).

From the repo root you can also run the pipeline without the browser:

```bash
python scripts/run_triave_case.py --case-file path/to/caso.txt
```

Optional environment variables:

- `OLLAMA_BASE_URL` — e.g. `http://127.0.0.1:11434` to append a short grounded answer via Ollama `POST /api/chat`.
- `OLLAMA_CHAT_MODEL` — defaults to `gemma3:1b` (must match `ollama list`).
- `CHAT_UI_PORT` — listen port (default `7860`).
- `LAW_CHAT_STREAM_PAUSE_SEC` — optional UI delay between **displayed** word chunks in the law assistant after Ollama’s HTTP stream (default `0.012`; `0` disables artificial pacing only).
- `TRIAVE_ESTADO_MAX_CHARS` — maximum characters shown in the TRIAVE **Estado** thought panel per update (default `12000`).
- `TRIAVE_PREVIEW_STREAM_MIN_CHARS` — minimum new characters before refreshing the TRIAVE Markdown preview during an LLM step (default `160`).
- `TRIAVE_PREVIEW_STREAM_MIN_INTERVAL_SEC` — minimum seconds between those preview refreshes (default `0.04`; use `0` with a low char threshold for very chatty updates).

## Tests

```bash
pytest tests -q
```

See `docs/roadmap.md` for the longer-term plan.

