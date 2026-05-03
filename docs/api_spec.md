# API specification

The FastAPI app in `src/api/main.py` exposes a minimal `/health` route until you add RAG endpoints.

Planned extensions (document here as you implement them):

- `POST /query` — body: question, optional filters (topic, year)
- `POST /ingest` — admin-only re-index triggers
