# Portuguese Law RAG

Prototype and production-oriented layout for semantic retrieval over Portuguese legal CSVs (Chroma + multilingual-e5-large, optional BM25 hybrid).

## Layout

- `data/raw/` — source CSVs (see `data/raw/laws/`)
- `data/processed/` — derived tables (e.g. smoke corpora)
- `data/indexes/` — Chroma (`chroma_db/`), dense E5 index (`e5_index/`), future LightRAG (`lightrag_index/`)
- `src/` — application code (`retrieval`, `agents`, `api`, …)
- `scripts/` — CLI builders and one-off tools
- `notebooks/` — experiments (start with `01_embedding_smoke_test.ipynb`)
- `config/` — `settings.py`, `logging.yaml`, `.env.example`
- `tests/` — `pytest`
- `docs/` — architecture notes and roadmap

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

Copy `config/.env.example` to `.env` at the **project root** when you add API keys.

Run Python with `PYTHONPATH` set to the repo root (or `cd` into the repo) so imports like `from src.retrieval import LawRetriever` resolve.

## Common commands

```bash
# Build Chroma from a CSV (defaults to data/indexes/chroma_db)
python scripts/build_chroma_law_db.py --csv data/raw/laws/tokens_df.csv --text-column summary

# Dense E5 index (numpy + jsonl) under data/indexes/e5_index
python scripts/embed_laws.py --max-chunks 100

python scripts/search_e5_index.py -q "compensação atraso voo" -k 5
```

## API (optional)

```bash
pip install fastapi uvicorn
uvicorn src.api.main:app --reload --app-dir .
```

## Tests

```bash
pytest tests -q
```

See `docs/roadmap.md` for the longer-term plan.
