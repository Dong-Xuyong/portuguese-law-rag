# Architecture

- **Ingestion**: CSVs under `data/raw/laws/`; `scripts/build_chroma_law_db.py` writes Chroma + BM25 sidecar; `scripts/embed_laws.py` writes a standalone numpy index.
- **Retrieval**: `src/retrieval/law_retrieval.py` loads Chroma, applies E5 `query:` / `passage:` prefixes, optional RRF hybrid with BM25.
- **Next**: LightRAG (`lightrag_retrieval.py`), Mem0 (`memory/`), LangGraph agents (`agents/`), TensorZero gateway (`gateway/`), FastAPI (`api/`).

Treat third-party agent frameworks and reference repos as **installed packages** or external clones, not vendored source under `src/`.
