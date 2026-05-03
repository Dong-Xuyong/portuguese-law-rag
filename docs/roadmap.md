# Portuguese Law RAG App — Full Toolkit & Roadmap

A practical stack map and phased roadmap for building a retrieval-augmented legal assistant focused on Portuguese law. Tailored to a **Python** workflow, **local GPU** (e.g. RTX 5060 Ti 16GB), **32GB RAM**, **Windows 11**, and an existing **Kaggle + DeepSeek** pipeline that currently passes **CSV text** to the LLM without embeddings.

---

## 1. Your context (baseline)

| Item | Notes |
|------|--------|
| Hardware | RTX 5060 Ti 16GB VRAM, AMD Ryzen 7 8700F, 32GB RAM — enough for **multilingual embeddings** and **mid-size local LLMs** (e.g. via Ollama), not for training huge models from scratch. |
| Data | Tribunal / legislation data already collected (e.g. **5 tribunals**, CSVs in this repo). |
| Current RAG | **DeepSeek** on Kaggle; pipeline is **not** true vector RAG yet — it is closer to **filter + prompt** with raw text. |
| Upgrade thesis | **Embeddings + vector store + hybrid retrieval** are the highest-leverage changes before UI and production API. |

---

## 2. End-to-end architecture (layers)

```mermaid
flowchart TB
  subgraph data [01 Data]
    A1[PDFs / HTML / APIs]
    A2[Scraped decisions]
  end
  subgraph proc [02 Processing]
    B1[Extract / clean / OCR]
    B2[Chunking + metadata]
  end
  subgraph emb [03 Embeddings]
    C1[Multilingual encoders]
  end
  subgraph vs [04 Vector store]
    D1[Index + namespaces]
  end
  subgraph ret [05 Retrieval]
    E1[Semantic + BM25 hybrid]
  end
  subgraph llm [06 LLM]
    F1[Local / cloud]
  end
  subgraph rag [07 RAG orchestration]
    G1[LlamaIndex / LangChain / custom]
  end
  subgraph eval [08 Evaluation]
    H1[RAGAS / manual QA set]
  end
  subgraph api [09 API]
    I1[FastAPI]
  end
  subgraph ui [10 UI]
    J1[Streamlit / Gradio / Next.js]
  end
  data --> proc --> emb --> vs --> ret --> rag --> llm
  rag --> eval
  rag --> api --> ui
```

---

## 3. Toolkit by layer (what to use)

| Layer | Purpose | Local-first options | Cloud / managed | Portuguese law notes |
|-------|---------|----------------------|-----------------|------------------------|
| **01 — Data** | Source documents | Files in `data/raw/laws/`, future PDFs from **Diário da República**, court sites | Official APIs if available | Keep **citation metadata** (tribunal, processo, data, acórdão ID). |
| **02 — Processing** | Text extraction, structure | **PyMuPDF** (`fitz`), **pdfplumber**; **pandas** for tabular joins | — | Legal text: preserve **article numbers**, **alíneas**, **Código** references in chunk metadata. |
| **02b — OCR** (if scans) | Image PDFs | **Tesseract** (+ `por`), **EasyOCR** | Cloud OCR APIs | Many PT legal PDFs are text-based; OCR only when needed. |
| **03 — Embeddings** | Semantic search | **sentence-transformers**: `intfloat/multilingual-e5-large` (or **small** if VRAM tight); alternatives: `paraphrase-multilingual-mpnet` | OpenAI / Cohere / Vertex embeddings | **Biggest quality jump** vs passing raw CSV rows: PT + EN legal terms benefit from **multilingual** models. |
| **04 — Vector store** | Durable similarity index | **ChromaDB**, **FAISS**, **LanceDB**; **pgvector** if you already use Postgres | **Pinecone**, Weaviate, Qdrant Cloud | Replace **CSV-only filtering** with **ANN search** + metadata filters (tribunal, year, tema). |
| **05 — Retrieval** | Find the right chunks | **Hybrid**: dense vectors + **BM25** (e.g. rank_bm25, Elasticsearch OpenSearch); rerankers optional | Hosted hybrid search products | **Article numbers** and **decree references** often match better with **lexical** (BM25) than pure embedding. |
| **06 — LLM** | Answer + cite | **Ollama**: Qwen3 14B or similar fits 16GB with quantization; **llama.cpp** | **DeepSeek** (existing), Claude, GPT-4 | Use **strict prompts**: cite sources, refuse if context insufficient. |
| **07 — RAG framework** | Wiring loaders, retrievers, chains | **LlamaIndex** or **LangChain**; or **keep a thin custom** layer | — | You already have a **custom** pipeline on Kaggle — migrate **incrementally** (embed → store → retrieve). |
| **08 — Evaluation** | Measure quality | **RAGAS** (+ small **golden** Q/A set) | Human review in spreadsheet | Build **20–30** test questions from real **acórdãos** you trust. |
| **09 — Backend / API** | Serve RAG as a service | **FastAPI** (async, OpenAPI) | — | Add auth, rate limits, and logging when you productionize. |
| **10 — Frontend** | Demo or product | **Streamlit** / **Gradio** (fast); **Next.js** if you want a full web app | — | **Streamlit** is enough for portfolio / interviews with minimal code. |

**Observability (when you productionize):** **LangSmith**, **Phoenix**, or OpenTelemetry — not required for v0.

---

## 4. Status vs your current setup

| Layer | Status | Comment |
|-------|--------|---------|
| Data / scraping | Done (partial) | CSVs and tribunal coverage — keep provenance fields. |
| Processing | Partial | Solid extraction + **chunking strategy** still worth formalizing. |
| Embeddings | **Needed** | No proper embedding model = no real semantic retrieval yet. |
| Vector store | **Needed** | Move off “CSV as database” for retrieval at scale. |
| Hybrid retrieval | **Needed** | Especially for legal **citations** and identifiers. |
| LLM | Done (cloud) | DeepSeek; optional **local** Ollama for offline / cost control. |
| RAG framework | Partial | Custom pipeline — OK if you add vector path cleanly. |
| Evaluation | **Needed** | Without **RAGAS** + a **gold set**, you cannot know if changes help. |
| API | Not started | **FastAPI** when wrapping for multiple clients. |
| UI | Not started | **Streamlit** for fastest demo. |

---

## 5. Priority order (honest sequencing)

This is the order that usually yields the **most retrieval quality per hour of work** for your situation:

1. **Layer 03 — Embeddings** — `multilingual-e5-large` (or `e5-base` if VRAM is tight) is the **single biggest upgrade** over passing raw CSV text to the LLM. Portuguese-aware dense retrieval changes everything.
2. **Layer 04 — Vector store** — e.g. **ChromaDB** (or FAISS) to replace CSV-only filtering. Often **one focused weekend** of work for a first version.
3. **Layer 05 — Hybrid retrieval** — **BM25 + semantic**. Legal text has **exact references** (artigos, diplomas) that embeddings alone can miss; BM25 catches them well.
4. **Layer 08 — RAGAS + test set** — **20–30** curated Q/A pairs from real tribunal text. Without this, tuning is **guesswork**.
5. **Layer 10 — Streamlit UI** — Very small surface area to a **demo** you can show (e.g. interviews).
6. **Layers 09 + observability (FastAPI, LangSmith, etc.)** — When you **productionize** or need multiple clients — not required for a strong **local / notebook** RAG v1.

---

## 6. Roadmap — phased steps

### Phase A — True retrieval (highest priority)

| Step | Action | Done when |
|------|--------|-----------|
| A.1 | Pick embedding model: start with **`intfloat/multilingual-e5-large`** (or `-base` if OOM). | Model runs on GPU/CPU in a notebook/script. |
| A.2 | Define **chunking**: size (e.g. 512–1024 tokens), overlap, and **metadata** (source file, tribunal, date, article if parsed). | Chunk schema documented; sample chunks reviewed in Portuguese. |
| A.3 | Embed all chunks; store in **ChromaDB** (or FAISS + sidecar metadata). | You can run a **k-NN query** and get sensible neighbors for a PT legal query. |
| A.4 | Swap Kaggle/CSV “context” step: **retrieve top-k** chunks → pass to DeepSeek (or local LLM). | End-to-end answer uses **retrieved** text, not whole-table dumps. |

### Phase B — Hybrid search and quality

| Step | Action | Done when |
|------|--------|-----------|
| B.1 | Add **BM25** (or lightweight lexical index) over the same chunks. | You can merge BM25 + vector scores (simple weighted fusion or rerank). |
| B.2 | Tune **k**, **filters**, and chunk size using errors you see on PT queries. | Qualitative improvement on **citation-style** questions. |
| B.3 | Create **20–30** gold Q/A pairs (question + ideal supporting spans + short answer). | JSON/CSV gold set versioned in repo. |
| B.4 | Run **RAGAS** (faithfulness, context precision/recall as applicable). | Baseline scores saved; repeat after each change. |

### Phase C — Local LLM and cost control (optional)

| Step | Action | Done when |
|------|--------|-----------|
| C.1 | Install **Ollama**; pull **Qwen3 14B** (or similar) with a quantization that fits **16GB**. | Same RAG pipeline works **offline** with acceptable latency. |
| C.2 | Compare answers **DeepSeek vs local** on the gold set. | You know when cloud is worth the cost. |

### Phase D — Demo and product surface

| Step | Action | Done when |
|------|--------|-----------|
| D.1 | Minimal **Streamlit** app: query box, show retrieved chunks + generated answer. | Shareable demo (even local-only). |
| D.2 | **FastAPI** service wrapping retrieve → generate; optional Docker. | Another client (e.g. Next.js) can call your RAG. |
| D.3 | Hardening: env secrets, basic auth, logging, backup of index. | Ready for a small production pilot. |

---

## 7. Example install lines (Python)

Adjust versions to your environment; use a **venv** or **conda**.

```bash
# Core ML / RAG
pip install sentence-transformers chromadb rank-bm25 pandas pymupdf

# Optional frameworks (pick one or combine lightly)
pip install llama-index langchain langchain-community

# Evaluation
pip install ragas datasets

# API + UI
pip install fastapi uvicorn streamlit

# OCR only if you need scanned PDFs
# pip install pytesseract easyocr
```

**VRAM tip:** If `multilingual-e5-large` is too heavy for simultaneous LLM on GPU, embed **offline** in batches, save the vector DB, and run the LLM separately — or use **e5-base** / CPU embeddings.

---

## 8. Risk checklist (Portuguese law RAG)

- **Hallucinated articles** — Require citations from retrieved chunks; reject if no support.
- **Outdated law** — Store **consolidation date** / version in metadata; warn when uncertain.
- **Jurisdiction** — Metadata for tribunal level and area (civil, labor, etc.).
- **Privacy** — If you later index non-public documents, add access control and retention policy.

---

## 9. Summary

| Priority | Layer | Tooling focus |
|----------|--------|----------------|
| 1 | Embeddings | `multilingual-e5-*`, sentence-transformers |
| 2 | Vector DB | ChromaDB / FAISS + metadata |
| 3 | Retrieval | BM25 + semantic hybrid |
| 4 | Eval | RAGAS + 20–30 gold cases |
| 5 | Demo | Streamlit |
| 6 | Prod | FastAPI + auth + observability |

This file is the single roadmap reference: **data → process → embed → index → hybrid retrieve → orchestrate → evaluate → API → UI**, with your **next decisive moves** in **Phase A** and **Phase B**.

---

*Generated as a planning artifact for the “Portugues Law app” workspace. Update Phase checkpoints as you implement each layer.*
