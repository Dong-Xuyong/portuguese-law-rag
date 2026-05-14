"""
Semantic retrieval (Chroma + sentence-transformers).

**Embedding model:** defaults to Portuguese Serafim. For ``intfloat/multilingual-e5-*``,
stored documents and queries use the E5 ``passage:`` / ``query:`` prefixes (see
``src.retrieval.embeddings``). For Serafim and other models, prefixes are **not** applied.

**Index alignment:** Chroma vectors must be built with the **same** model and prefix
rules as query-time (re-run ``scripts/build_chroma_law_db.py`` after changing models).
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Literal

import numpy as np
from rank_bm25 import BM25Okapi

from .embeddings import query_text


def _project_root() -> Path:
    """Repository root (`Portugues Law app/`), two levels above this file."""
    return Path(__file__).resolve().parents[2]


def _default_chroma_dir() -> Path:
    return _project_root() / "data" / "indexes" / "chroma_db"


def _chroma_where(
    topic: str | None,
    year: str | None,
    website: str | None = None,
) -> dict[str, Any] | None:
    clauses: list[dict[str, Any]] = []
    if topic:
        clauses.append({"topic": topic})
    if year:
        clauses.append({"year": year})
    if website:
        clauses.append({"website": website})
    if not clauses:
        return None
    if len(clauses) == 1:
        return clauses[0]
    return {"$and": clauses}


def _rrf_fusion(
    ranked_id_lists: list[list[str]],
    k: int = 60,
    *,
    return_scores: bool = False,
) -> list[str] | list[tuple[str, float]]:
    scores: dict[str, float] = {}
    for ids in ranked_id_lists:
        for rank, doc_id in enumerate(ids, start=1):
            scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (k + rank)
    ranked = sorted(scores.keys(), key=lambda x: scores[x], reverse=True)
    if return_scores:
        return [(doc_id, scores[doc_id]) for doc_id in ranked]
    return ranked


def _default_embedding_model() -> str:
    return "PORTULAN/serafim-335m-portuguese-pt-sentence-encoder"


def _default_hf_cache() -> Path:
    return _project_root() / "models" / "hf"


def _uses_e5_prefixes(model_name: str, explicit: bool | None) -> bool:
    if explicit is not None:
        return explicit
    return model_name.startswith("intfloat/") and "e5" in model_name.lower()


class LawRetriever:
    """
    Load once; reuse for many queries.
    Default Chroma path: ``data/indexes/chroma_db`` under the project root.
    """

    _METADATA_DISTINCT_FIELDS = ("topic", "year", "website")

    def __init__(
        self,
        db_path: str | Path | None = None,
        collection_name: str = "portuguese_law",
        model_name: str | None = None,
        device: str | None = None,
        *,
        e5_prefixes: bool | None = None,
        cache_folder: str | Path | None = None,
    ):
        import torch
        from sentence_transformers import SentenceTransformer
        import chromadb

        self._db_path = Path(db_path) if db_path else _default_chroma_dir()
        self._collection_name = collection_name
        mid = model_name or _default_embedding_model()
        self._model_name = mid
        self._e5_prefixes = _uses_e5_prefixes(mid, e5_prefixes)

        dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
        cache = Path(cache_folder) if cache_folder else _default_hf_cache()
        cache.mkdir(parents=True, exist_ok=True)
        self._model = SentenceTransformer(mid, device=dev, cache_folder=str(cache))
        client = chromadb.PersistentClient(path=str(self._db_path))
        self._collection = client.get_collection(collection_name)
        self._sidecar_path = self._db_path / "bm25_sidecar.jsonl"
        self._distinct_metadata_cache: dict[str, list[str]] = {}

    def get_distinct_metadata(
        self,
        field: Literal["topic", "year", "website"],
        *,
        batch_size: int = 4096,
    ) -> list[str]:
        """
        Sorted unique non-empty string values for ``field`` in the collection metadata.
        Results are cached per field on this ``LawRetriever`` instance.
        """
        if field not in self._METADATA_DISTINCT_FIELDS:
            raise ValueError(f"field must be one of {self._METADATA_DISTINCT_FIELDS}, got {field!r}")
        if field in self._distinct_metadata_cache:
            return list(self._distinct_metadata_cache[field])

        seen: set[str] = set()
        offset = 0
        while True:
            batch = self._collection.get(
                include=["metadatas"],
                limit=batch_size,
                offset=offset,
            )
            ids = batch.get("ids") or []
            if not ids:
                break
            for meta in batch.get("metadatas") or []:
                if not meta:
                    continue
                raw = meta.get(field)
                if raw is None:
                    continue
                s = str(raw).strip()
                if s:
                    seen.add(s)
            offset += len(ids)
            if len(ids) < batch_size:
                break

        out = sorted(seen, key=lambda x: (x.lower(), x))
        self._distinct_metadata_cache[field] = out
        return list(out)

    def _query_for_encode(self, query: str) -> str:
        q = query.strip()
        return query_text(q) if self._e5_prefixes else q

    def retrieve(
        self,
        query: str,
        topic: str | None = None,
        year: str | None = None,
        website: str | None = None,
        n_results: int = 20,
    ) -> list[dict[str, Any]]:
        """
        Dense retrieval only. Optional metadata filters (topic / year / website) match stored strings.
        """
        qe = self._model.encode(
            [self._query_for_encode(query)],
            normalize_embeddings=True,
        )

        where = _chroma_where(topic, year, website)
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
        website: str | None = None,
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
            return self.retrieve(
                query,
                topic=topic,
                year=year,
                website=website,
                n_results=n_results,
            )

        rows = self._load_sidecar_filtered(topic, year, website)
        if not rows:
            return []

        ids_sem = self._rank_semantic_ids(query, topic, year, website, semantic_pool)
        ids_bm25 = self._rank_bm25_ids(query, rows, bm25_pool)

        fused = _rrf_fusion([ids_sem, ids_bm25], k=rrf_k, return_scores=True)[:n_results]

        out: list[dict[str, Any]] = []

        for fid, rrf_score in fused:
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
                    "similarity": round(rrf_score, 4),
                    "source": "hybrid_rrf",
                }
            )
        return out

    def _load_sidecar_filtered(
        self,
        topic: str | None,
        year: str | None,
        website: str | None,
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
                if website and m.get("website") != website:
                    continue
                rows.append(rec)
        return rows

    def _rank_semantic_ids(
        self,
        query: str,
        topic: str | None,
        year: str | None,
        website: str | None,
        n_results: int,
    ) -> list[str]:
        qe = self._model.encode(
            [self._query_for_encode(query)],
            normalize_embeddings=True,
        )
        where = _chroma_where(topic, year, website)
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
    website: str | None = None,
    n_results: int = 20,
    db_path: Path | None = None,
    hybrid: bool = False,
) -> list[dict[str, Any]]:
    """One-shot without keeping the model in your own variable."""
    r = LawRetriever(db_path=db_path)
    if hybrid:
        return r.retrieve_hybrid(
            query,
            topic=topic,
            year=year,
            website=website,
            n_results=n_results,
        )
    return r.retrieve(
        query, topic=topic, year=year, website=website, n_results=n_results
    )


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("-q", "--query", required=True)
    ap.add_argument("--topic", default=None)
    ap.add_argument("--year", default=None)
    ap.add_argument("--website", default=None)
    ap.add_argument("-k", type=int, default=5)
    ap.add_argument("--hybrid", action="store_true")
    args = ap.parse_args()

    ret = LawRetriever()
    fn = ret.retrieve_hybrid if args.hybrid else ret.retrieve
    hits = fn(
        args.query,
        topic=args.topic,
        year=args.year,
        website=args.website,
        n_results=args.k,
    )
    for i, h in enumerate(hits, 1):
        print(f"--- {i} sim={h.get('similarity')} {h.get('metadata')}")
        body = h.get("text") or ""
        print((body[:400] + "…") if len(body) > 400 else body)
        print()
