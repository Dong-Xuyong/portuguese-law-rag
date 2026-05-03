"""
API entry point. Install with: pip install fastapi uvicorn

Run: uvicorn src.api.main:app --reload --app-dir .
"""
from __future__ import annotations

try:
    from fastapi import FastAPI
except ImportError as e:
    raise SystemExit("Install fastapi and uvicorn to run the API.") from e

app = FastAPI(title="Portuguese Law RAG", version="0.1.0")


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}
