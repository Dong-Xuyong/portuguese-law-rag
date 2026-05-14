---
name: embedding strategy tokens_df
overview: Deliver a single Jupyter notebook that builds the Chroma + BM25 index from both `tokens_df.csv` (preferring its `summary`) and `final_topic_df.csv` (text-only), embedded via local Ollama `bge-m3`. Self-contained — runs end to end, with a verification cell that queries the resulting index.
todos:
  - id: notebook-create
    content: "Create notebooks/05_build_chroma_bge_m3.ipynb with the cells specified below"
    status: pending
  - id: notebook-run
    content: "Run the notebook top-to-bottom (Ollama must be up). Confirm it produces data/indexes/chroma_db/ + bm25_sidecar.jsonl + chroma_build_config.json"
    status: pending
  - id: retriever-followup
    content: "Follow-up (separate task, not in the notebook): swap LawRetriever's query encoder from sentence-transformers to OllamaEmbedder so existing CLI works against the new index"
    status: pending
isProject: false
---

# Embedding notebook: bge-m3 over tokens_df + final_topic_df

## Decisions (locked)

- **Deliverable**: a Jupyter notebook at `notebooks/05_build_chroma_bge_m3.ipynb`. The existing build script [`scripts/build_chroma_law_db.py`](scripts/build_chroma_law_db.py) stays untouched for now; we can derive a script from the notebook later if you want.
- **Sources** (both):
  - [`data/raw/laws/tokens_df.csv`](data/raw/laws/tokens_df.csv) — header `folder, filename, text, is_empty, year, website, Topic, tokens, summary`.
  - [`data/raw/laws/final_topic_df.csv`](data/raw/laws/final_topic_df.csv) — header `folder, filename, text, is_empty, year, website, Topic` (no `summary`).
- **Merge strategy**: concat both → **dedupe by `(folder, filename)`**, preferring `tokens_df` when both contain the same key (because it has `summary`).
- **Body per row**: `summary` if non-empty, else `text`. Track which one in a `body_source` metadata field (`"summary"` / `"text"`).
- **Filters**: drop rows where `is_empty` is truthy (handles `True`, `"True"`, `1`); drop rows where the resolved body is empty after `strip()`.
- **Embedding model**: `bge-m3` via local Ollama `POST http://localhost:11434/api/embed`. No `passage:` / `query:` prefixes (bge-m3 doesn't need them). Vectors L2-normalized in the notebook before insert.
- **Store**: Chroma at `data/indexes/chroma_db/` (collection `portuguese_law`, cosine) + BM25 sidecar JSONL at `data/indexes/chroma_db/bm25_sidecar.jsonl` + `data/indexes/chroma_db/chroma_build_config.json`. **Existing collection deleted before rebuild** (vector space is changing — old e5-large vectors are incompatible).

Reranker (Qwen3-Reranker-8B) and rewriting `LawRetriever` for Ollama are explicitly **out of this notebook's scope** (called out as a follow-up todo so the new index is queryable from the existing CLI).

## Pipeline

```mermaid
flowchart LR
  A["tokens_df.csv has summary"] --> M[Concat]
  B["final_topic_df.csv text only"] --> M
  M --> D["Dedupe by folder, filename prefer tokens_df"]
  D --> F["Filter is_empty and empty body"]
  F --> Body["body = summary OR text per row"]
  Body --> Ollama["Ollama bge-m3 /api/embed batched"]
  Ollama --> Norm["L2 normalize"]
  Norm --> Chroma["chroma_db / portuguese_law"]
  Body --> Sidecar["bm25_sidecar.jsonl"]
  Norm --> Verify["Verification cell encode query and query Chroma"]
```

## Notebook structure (cells)

The notebook will have ~12 cells, each small and re-runnable:

1. **Markdown intro** — what this notebook builds, prerequisites (`ollama list` shows `bge-m3`), expected runtime.
2. **Imports + config** — paths from project root, `OLLAMA_URL`, `EMBED_MODEL = "bge-m3"`, `BATCH_SIZE = 32`, `COLLECTION = "portuguese_law"`.
3. **Load both CSVs** — `pd.read_csv(..., low_memory=False)`; print shape, dtypes, head of each.
4. **Concat + dedupe** — `pd.concat([tokens, final])`, drop duplicates on `["folder","filename"]` keeping `tokens_df` rows (achieve by ordering `tokens_df` first then `keep="first"`). Print before/after counts.
5. **Filter `is_empty`** — robust truthiness:
   ```python
   def _truthy(v): return str(v).strip().lower() in {"true", "1", "yes"}
   df = df[~df["is_empty"].apply(_truthy)] if "is_empty" in df.columns else df
   ```
6. **Build `body` and `body_source`**:
   ```python
   summary = df.get("summary", pd.Series([""] * len(df))).fillna("").astype(str).str.strip()
   text    = df["text"].fillna("").astype(str).str.strip()
   df["body"] = summary.where(summary != "", text)
   df["body_source"] = np.where(summary != "", "summary", "text")
   df = df[df["body"] != ""].reset_index(drop=True)
   ```
   Print body-length percentiles + `body_source` breakdown so we know what's being indexed.
7. **Define `OllamaEmbedder`** (inline class, ~20 lines):
   ```python
   import httpx, numpy as np
   class OllamaEmbedder:
       def __init__(self, model="bge-m3", base_url="http://localhost:11434", timeout=180):
           self.model, self.base = model, base_url.rstrip("/")
           self.client = httpx.Client(timeout=timeout)
       def encode(self, texts, batch_size=32, normalize=True):
           out = []
           for i in range(0, len(texts), batch_size):
               r = self.client.post(f"{self.base}/api/embed",
                   json={"model": self.model, "input": texts[i:i+batch_size]})
               r.raise_for_status()
               out.extend(r.json()["embeddings"])
           m = np.asarray(out, dtype=np.float32)
           if normalize:
               m /= np.linalg.norm(m, axis=1, keepdims=True).clip(min=1e-12)
           return m
   ```
8. **Smoke-test embedder** — encode 2-3 dummy Portuguese strings, print shape + first 5 dims so a stalled Ollama is caught immediately.
9. **Embed the full corpus** — `tqdm` over batches, accumulate into a single `(N, 1024)` float32 array. Save to `data/indexes/chroma_db/embeddings.f32.npy` as a debug artifact.
10. **Write to Chroma**:
    - `chromadb.PersistentClient`, `delete_collection("portuguese_law")` (ignore if missing), `create_collection(... metadata={"hnsw:space":"cosine"})`.
    - Build metadata list: `topic, year, website, filename, folder, body_source` (all `str(...) or ""`).
    - `collection.add(ids, embeddings, documents=body, metadatas)` in chunks of 500.
11. **Write BM25 sidecar + build config**:
    ```python
    with sidecar.open("w", encoding="utf-8") as f:
        for i, (txt, meta) in enumerate(zip(df["body"], metadatas)):
            f.write(json.dumps({"id": str(i), "text": txt, "metadata": meta}, ensure_ascii=False) + "\n")
    ```
    Config records `embedding_provider="ollama"`, `embedding_model`, `embedding_dim`, `num_docs`, `sources=[<both csv basenames>]`, build timestamp.
12. **Verify** — encode one query (`"compensação atraso voo"`), `collection.query(...)`, print top-5 with `body_source`, `topic`, `filename`, and a body snippet. Confirms the index is queryable end-to-end.

## Why a notebook (vs. updating the script)

- You asked for a notebook — and it's the right tool here: row counts, body-length percentiles, and dedupe diffs are easier to inspect cell-by-cell than via prints in a script.
- The existing [`scripts/build_chroma_law_db.py`](scripts/build_chroma_law_db.py) was written for the e5-large pipeline and only handles one CSV. Rather than retrofitting it now, we let the notebook be authoritative; if you later want a CLI version, we promote the cells to a script.

## Notes / pitfalls

- **Vector space change**: any pre-existing `data/indexes/chroma_db/` is from `intfloat/multilingual-e5-large`. The notebook **deletes the collection** before rebuilding. The numpy E5 index at `data/indexes/e5_index/` (from [`scripts/embed_laws.py`](scripts/embed_laws.py)) becomes stale — leave it on disk but don't query it.
- **Same-rows hypothesis**: if `tokens_df.csv` and `final_topic_df.csv` are indeed identical row sets, dedupe will collapse them to the `tokens_df` row count (no harm, no duplicates). The cell prints before/after counts so you'll see this immediately.
- **Ollama batch endpoint**: `POST /api/embed` (plural) is the batch form returning `embeddings: [[...], ...]`. Older Ollama versions only have `/api/embeddings` (single). If the smoke-test cell fails with 404, fall back to per-doc encode.
- **Throughput**: bge-m3 on CPU Ollama is the bottleneck. If row count after dedupe is ~tens of thousands, expect minutes; if hundreds of thousands, plan for hours and consider a GPU-backed Ollama or running the notebook overnight. The build is one-shot, so this is acceptable.
- **`httpx` dependency**: not currently in [`requirements.txt`](requirements.txt) — the notebook will install it via `%pip install httpx` in the imports cell if missing, so the notebook is self-bootstrapping.
- **Query-side gap**: after this notebook runs, `python -m src.retrieval.law_retrieval -q ...` will still try to load `intfloat/multilingual-e5-large` and embed queries with the wrong model. The verification cell inside the notebook works fine; switching `LawRetriever` to `OllamaEmbedder` is tracked as the `retriever-followup` todo.

## Out of scope (deliberate)

- Refactoring [`src/retrieval/law_retrieval.py`](src/retrieval/law_retrieval.py) and [`src/retrieval/embeddings.py`](src/retrieval/embeddings.py) — separate, focused change.
- Reranker integration (Qwen3-Reranker-8B) — separate change.
- Article/sentence-level chunking (phase 2).
- Mirroring the index into a Dify Knowledge base (separate operational task).

## Open questions (call out before executing)

- **Ollama URL**: assumed `http://localhost:11434`. If the notebook server runs in a container/WSL targeting host Ollama, use `http://host.docker.internal:11434`.
- **Notebook filename**: proposing `notebooks/05_build_chroma_bge_m3.ipynb` to slot in after the existing `01–04_*` notebooks. Tell me if you'd rather it replace `01_embedding_smoke_test.ipynb`.
