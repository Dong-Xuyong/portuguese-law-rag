"""
Semantic retrieval (Chroma + e5) and optional BM25 hybrid (RRF).

Replaces slow LLM-based filtering: one embedding per query, metadata filters in Chroma.

E5 rule (non-negotiable):
  - Stored documents: "passage: " + text
  - Queries:          "query: " + text
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from .embeddings import QUERY_PREFIX


def _project_root() -> Path:
    """Repository root (`Portugues Law app/`), two levels above this file."""
    return Path(__file__).resolve().parents[2]


def _default_chroma_dir() -> Path:
    return _project_root() / "data" / "indexes" / "chroma_db"


def _chroma_where(topic: str | None, year: str | None) -> dict[str, Any] | None:
    if topic and year:
        return {"$and": [{"topic": topic}, {"year": year}]}
    if topic:
        return {"topic": topic}
    if year:
        return {"year": year}
    return None


def _rrf_fusion(ranked_id_lists: list[list[str]], k: int = 60) -> list[str]:
    scores: dict[str, float] = {}
    for ids in ranked_id_lists:
        for rank, doc_id in enumerate(ids, start=1):
            scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (k + rank)
    return sorted(scores.keys(), key=lambda x: scores[x], reverse=True)


class LawRetriever:
    """
    Load once; reuse for many queries.
    Default Chroma path: ``data/indexes/chroma_db`` under the project root.
    """

    def __init__(
        self,
        db_path: str | Path | None = None,
        collection_name: str = "portuguese_law",
        model_name: str = "intfloat/multilingual-e5-large",
        device: str | None = None,
    ):
        import torch
        from sentence_transformers import SentenceTransformer
        import chromadb

        self._db_path = Path(db_path) if db_path else _default_chroma_dir()
        self._collection_name = collection_name
        self._model_name = model_name

        dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self._model = SentenceTransformer(model_name, device=dev)
        client = chromadb.PersistentClient(path=str(self._db_path))
        self._collection = client.get_collection(collection_name)
        self._sidecar_path = self._db_path / "bm25_sidecar.jsonl"

    def retrieve(
        self,
        query: str,
        topic: str | None = None,
        year: str | None = None,
        n_results: int = 20,
    ) -> list[dict[str, Any]]:
        """
        Dense retrieval only. Optional metadata filters (topic / year) match stored strings.
        """
        qe = self._model.encode(
            [QUERY_PREFIX + query.strip()],
            normalize_embeddings=True,
        )

        where = _chroma_where(topic, year)
        results = self._collection.query(
            query_embeddings=qe.tolist(),
            n_results=n_results,
            where=where,
            include=["documents", "metadatas", "distances"],
        )

        out: list[dict[str, Any]] = []
        for doc, meta, dist in zip(
            results["documents"][0],
            results["metadatas"][0],
            results["distances"][0],
        ):
            out.append(
                {
                    "text": doc,
                    "metadata": meta,
                    "similarity": round(float(1.0 - dist), 4),
                }
            )
        return out

    def retrieve_hybrid(
        self,
        query: str,
        topic: str | None = None,
        year: str | None = None,
        n_results: int = 20,
        semantic_pool: int = 50,
        bm25_pool: int = 50,
        rrf_k: int = 60,
    ) -> list[dict[str, Any]]:
        """
        RRF merge of Chroma (semantic) and BM25 on the metadata-filtered sidecar.
        Catches regulation codes / article numbers (lexical) + paraphrase (semantic).
        """
        if not self._sidecar_path.is_file():
            return self.retrieve(query, topic=topic, year=year, n_results=n_results)

        from rank_bm25 import BM25Okapi

        rows = self._load_sidecar_filtered(topic, year)
        if not rows:
            return []

        ids_sem = self._rank_semantic_ids(query, topic, year, semantic_pool)
        ids_bm25 = self._rank_bm25_ids(query, rows, bm25_pool)

        fused = _rrf_fusion([ids_sem, ids_bm25], k=rrf_k)[:n_results]

        out: list[dict[str, Any]] = []
        for fid in fused:
            got = self._collection.get(
                ids=[fid],
                include=["documents", "metadatas"],
            )
            if not got.get("ids"):
                continue
            doc = got["documents"][0]
            meta = got["metadatas"][0]
            out.append(
                {
                    "text": doc,
                    "metadata": meta,
                    "similarity": None,
                    "source": "hybrid_rrf",
                }
            )
        return out

    def _load_sidecar_filtered(
        self, topic: str | None, year: str | None
    ) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        with self._sidecar_path.open(encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                m = rec.get("metadata") or {}
                if topic and m.get("topic") != topic:
                    continue
                if year and m.get("year") != year:
                    continue
                rows.append(rec)
        return rows

    def _rank_semantic_ids(
        self,
        query: str,
        topic: str | None,
        year: str | None,
        n_results: int,
    ) -> list[str]:
        qe = self._model.encode(
            [QUERY_PREFIX + query.strip()],
            normalize_embeddings=True,
        )
        where = _chroma_where(topic, year)
        results = self._collection.query(
            query_embeddings=qe.tolist(),
            n_results=n_results,
            where=where,
            include=[],
        )
        return list(results["ids"][0])

    def _rank_bm25_ids(
        self,
        query: str,
        rows: list[dict[str, Any]],
        n_results: int,
    ) -> list[str]:
        if not rows:
            return []
        corpus = [r["text"] for r in rows]
        ids = [r["id"] for r in rows]
        tokenized = [t.lower().split() for t in corpus]
        bm25 = BM25Okapi(tokenized)
        q_tokens = query.strip().lower().split()
        scores = bm25.get_scores(q_tokens)
        order = np.argsort(scores)[::-1][:n_results]
        return [ids[i] for i in order]


def hits_to_context(hits: list[dict[str, Any]], strip_passage_prefix: bool = True) -> str:
    """Join retrieved chunks for the LLM (optionally strip the e5 `passage: ` store prefix)."""
    parts: list[str] = []
    for h in hits:
        t = h.get("text") or ""
        if strip_passage_prefix and t.startswith("passage: "):
            t = t[len("passage: ") :]
        parts.append(t)
    return "\n\n---\n\n".join(parts)


def retrieve_standalone(
    query: str,
    topic: str | None = None,
    year: str | None = None,
    n_results: int = 20,
    db_path: Path | None = None,
    hybrid: bool = False,
) -> list[dict[str, Any]]:
    """One-shot without keeping the model in your own variable."""
    r = LawRetriever(db_path=db_path)
    if hybrid:
        return r.retrieve_hybrid(
            query, topic=topic, year=year, n_results=n_results
        )
    return r.retrieve(query, topic=topic, year=year, n_results=n_results)


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("-q", "--query", required=True)
    ap.add_argument("--topic", default=None)
    ap.add_argument("--year", default=None)
    ap.add_argument("-k", type=int, default=5)
    ap.add_argument("--hybrid", action="store_true")
    args = ap.parse_args()

    ret = LawRetriever()
    fn = ret.retrieve_hybrid if args.hybrid else ret.retrieve
    hits = fn(
        args.query,
        topic=args.topic,
        year=args.year,
        n_results=args.k,
    )
    for i, h in enumerate(hits, 1):
        print(f"--- {i} sim={h.get('similarity')} {h.get('metadata')}")
        body = h.get("text") or ""
        print((body[:400] + "…") if len(body) > 400 else body)
        print()
