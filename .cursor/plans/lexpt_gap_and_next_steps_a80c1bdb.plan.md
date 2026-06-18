---
name: LexPT gap and next steps
overview: "Your repo already delivers a credible **Phase A/B-style** retrieval core (Chroma, multilingual-E5 prefixes, BM25 hybrid, scripts). The LexPT diagram describes a **much larger product surface**: most agent, LightRAG, Mem0, UI, TensorZero, and ops pieces are **scaffolded or external**, not finished in Python. The highest-leverage next work is wiring **retrieve → generate → cite** behind one API (or Dify tool), then evaluation—not adding more frameworks first."
todos:
  - id: vertical-slice
    content: "Add POST /query (or Dify tool): LawRetriever → structured chunks + metadata; optional LLM with citation rule"
    status: pending
  - id: deps-api
    content: Formalize FastAPI/uvicorn in requirements or extras when API is canonical
    status: pending
  - id: gold-eval
    content: Version small PT gold QA set under data/evaluation/; flesh out scripts/run_evaluation.py
    status: pending
  - id: retriever-agent
    content: Implement retrieve_for_agent wrapping LawRetriever before LangGraph
    status: pending
  - id: roadmap-sync
    content: Refresh docs/roadmap.md §4 status table to match Chroma+E5+BM25 reality
    status: pending
  - id: defer-frameworks
    content: Defer LightRAG/Mem0/TensorZero until slice + eval show need
    status: pending
isProject: false
---

# LexPT vision vs this repo

## How your implementation is (honest read)

**Strong:** You have a **real retrieval spine**—not just folders on a diagram. [`src/retrieval/law_retrieval.py`](c:\Users\Dong\Desktop\Projects\Portugues Law app\src\retrieval\law_retrieval.py) implements Chroma persistence, `intfloat/multilingual-e5-large` with correct **E5 `query:` / `passage:`** rules, optional **BM25 + RRF** fusion, and metadata filters. That matches the best parts of your own roadmap in [`docs/roadmap.md`](c:\Users\Dong\Desktop\Projects\Portugues Law app\docs\roadmap.md) (Phases A–B: embed, index, hybrid). Scripts under [`scripts/`](c:\Users\Dong\Desktop\Projects\Portugues Law app\scripts\) and layout in [`README.md`](c:\Users\Dong\Desktop\Projects\Portugues Law app\README.md) are coherent.

**Thin / stub:** The **product layer** you sketched in LexPT is mostly **placeholders** in `src/`:

| Area | File(s) | Reality |
|------|---------|--------|
| HTTP API | [`src/api/main.py`](c:\Users\Dong\Desktop\Projects\Portugues Law app\src\api\main.py) | Only **`/health`**; FastAPI is commented out in [`requirements.txt`](c:\Users\Dong\Desktop\Projects\Portugues Law app\requirements.txt) |
| Orchestration | [`src/agents/orchestrator.py`](c:\Users\Dong\Desktop\Projects\Portugues Law app\src\agents\orchestrator.py) | `NotImplementedError` (“LangGraph / ADK later”) |
| Retriever/analyst agents | [`retriever_agent.py`](c:\Users\Dong\Desktop\Projects\Portugues Law app\src\agents\retriever_agent.py), [`analyst_agent.py`](c:\Users\Dong\Desktop\Projects\Portugues Law app\src\agents\analyst_agent.py) | Stubs |
| Safety | [`safety_agent.py`](c:\Users\Dong\Desktop\Projects\Portugues Law app\src\agents\safety_agent.py) | Pass-through (`True, response`)—no Parlant/policy engine |
| LightRAG | [`src/retrieval/lightrag_retrieval.py`](c:\Users\Dong\Desktop\Projects\Portugues Law app\src\retrieval\lightrag_retrieval.py) | Shell + path helper; **`NotImplementedError` on query** |
| Mem0 | [`src/memory/user_memory.py`](c:\Users\Dong\Desktop\Projects\Portugues Law app\src\memory\user_memory.py) | Not wired |
| TensorZero | [`src/gateway/tensorzero_client.py`](c:\Users\Dong\Desktop\Projects\Portugues Law app\src\gateway\tensorzero_client.py) | Config path helper only |
| Eval | [`scripts/run_evaluation.py`](c:\Users\Dong\Desktop\Projects\Portugues Law app\scripts\run_evaluation.py) | Stub print |

**Tests:** [`tests/test_retrieval.py`](c:\Users\Dong\Desktop\Projects\Portugues Law app\tests\test_retrieval.py) is **layout/settings smoke**, not retrieval quality—it does not require Chroma/GPU.

**Doc drift:** [`docs/roadmap.md`](c:\Users\Dong\Desktop\Projects\Portugues Law app\docs\roadmap.md) Section **“4. Status vs your current setup”** still marks embeddings / vector store / hybrid as **“Needed”**; that is **out of date** relative to [`README.md`](c:\Users\Dong\Desktop\Projects\Portugues Law app\README.md) and `LawRetriever`.

```mermaid
flowchart LR
  subgraph done [Implemented]
    CSV[CSV corpus]
    Emb[E5 embeddings]
    Chroma[Chroma index]
    BM25[BM25 plus RRF]
    Scripts[Builder or search CLI]
  end
  subgraph partial [Partial or external]
    Dify[Dify workflows]
    API[FastAPI health only]
  end
  subgraph todo [LexPT stubs]
    LG[LightRAG]
    M0[Mem0]
    LGfx[LangGraph orchestrator]
    LLMGen[retrieve to LLM cite loop]
    T0[TensorZero]
    FE[Custom frontend]
  end
  CSV --> Emb --> Chroma --> BM25 --> Scripts
  Chroma -.-> LLMGen
  Dify -.-> API
```

## Where you are on the LexPT tree (mapped)

- **User interface:** **Dify = prototyping path outside repo** ([`docs/dify_setup.md`](c:\Users\Dong\Desktop\Projects\Portugues Law app\docs\dify_setup.md), [`deployments/dify_workflow.yml`](c:\Users\Dong\Desktop\Projects\Portugues Law app\deployments\dify_workflow.yml)). **Custom frontend / PWA:** not in this repo.
- **Prompting / CoT / ReAct / structured output:** Naturally lives in **Dify or future agent code**; not centralized in-repo yet.
- **Advanced RAG:** **Dense + lexical hybrid is in-repo.** **LightRAG, Mem0, rerankers, Weaviate/pgvector** — vision-level; **not integrated** (Chroma is the store you actually use).
- **Multi-agent (LangGraph / ADK):** **Scaffold only** ([`src/agents/`](c:\Users\Dong\Desktop\Projects\Portugues Law app\src\agents\)).
- **Production hardening:** Docker stubs exist ([`deployments/`](c:\Users\Dong\Desktop\Projects\Portugues Law app\deployments\)); TensorZero/MCP Toolbox/Parlant/CI — **mostly not implemented** in Python.
- **Continuous learning:** **Data expansion** possible via `data/raw/`; **feedback loops and fine-tuning** — future.

So: you are **past “CSV-only”** and **into solid first-generation RAG infrastructure**; LexPT describes **multi-system product** you have **planned and partially sketched**, not shipped in this codebase.

## What to do next (recommended order)

1. **Single vertical slice:** Expose **`POST /query`** (or one Dify HTTP tool target) that: embeds query → `LawRetriever.retrieve` → returns **chunks + citations metadata** → optional LLM answer with **“must cite sources”** prompt. Until this exists end-to-end, agents and LightRAG are premature complexity.

2. **Unblock the API dependency:** Uncomment or document **`fastapi` / `uvicorn`** in [`requirements.txt`](c:\Users\Dong\Desktop\Projects\Portugues Law app\requirements.txt) once you rely on `/query` locally (README already describes install).

3. **Gold set + baseline eval:** Implement [`scripts/run_evaluation.py`](c:\Users\Dong\Desktop\Projects\Portugues Law app\scripts\run_evaluation.py) with a small **`data/evaluation/`** JSON/CSV (20–30 PT questions); measure retrieval hit rate or integrate RAGAS when you add generation. Matches your roadmap Phase B—you already justified why this beats random tuning.

4. **Implement `retrieve_for_agent` before LangGraph:** Make [`src/agents/retriever_agent.py`](c:\Users\Dong\Desktop\Projects\Portugues Law app\src\agents\retriever_agent.py) call `LawRetriever` with sane defaults **before** importing LangGraph—keeps orchestration a swap-in later ([`docs/architecture.md`](c:\Users\Dong\Desktop\Projects\Portugues Law app\docs\architecture.md) already says frameworks should be packages, not noise).

5. **LightRAG / Mem0 / TensorZero:** Treat as **Phase 2+** after (1)(3): add **when** naive RAG hits a concrete wall (graph-heavy queries, long-term personalization, unified model routing)—avoid parallel framework integration without a failing test case.

6. **Housekeeping:** Update [`docs/roadmap.md`](c:\Users\Dong\Desktop\Projects\Portugues Law app\docs\roadmap.md) Section 4 to reflect **embeddings + Chroma + hybrid done**, so future-you does not underestimate progress.
