# Architecture

- **Ingestion**: CSVs under `data/raw/laws/`; `scripts/build_chroma_law_db.py` writes Chroma + BM25 sidecar; `scripts/embed_laws.py` writes a standalone numpy index.
- **Retrieval**: `src/retrieval/law_retrieval.py` loads Chroma, applies E5 `query:` / `passage:` prefixes, optional RRF hybrid with BM25.
- **Next**: LightRAG (`lightrag_retrieval.py`), Mem0 (`memory/`), LangGraph agents (`agents/`), TensorZero gateway (`gateway/`), FastAPI (`api/`).

Treat third-party agent frameworks and reference repos as **installed packages** or external clones, not vendored source under `src/`.

## Dify (external)

**[Dify](https://dify.ai)** is not part of this codebase: it provides the hosted or self-hosted **web UI**, chat, and workflow canvas. This repo only keeps the **exported workflow** under `deployments/dify_workflow.yml` and setup notes in `docs/dify_setup.md`. Your FastAPI or agent service remains the backend that Dify calls via HTTP tools.
