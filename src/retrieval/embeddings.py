"""E5-style prefixes and small helpers (keep in sync with Chroma build scripts)."""

from __future__ import annotations

PASSAGE_PREFIX = "passage: "
QUERY_PREFIX = "query: "


def passage_text(body: str) -> str:
    return PASSAGE_PREFIX + body.strip()


def query_text(q: str) -> str:
    return QUERY_PREFIX + q.strip()
