# API specification

The FastAPI app in `src/api/main.py` exposes a minimal `/health` route until you add RAG endpoints.

If you use **[Dify](https://dify.ai)** as the front end, configure HTTP / tool nodes in the Dify workflow to call these endpoints once implemented (see `docs/dify_setup.md` and `deployments/dify_workflow.yml`).

Planned extensions (document here as you implement them):

- `POST /query` — body: question, optional filters (topic, year)
- `POST /ingest` — admin-only re-index triggers
