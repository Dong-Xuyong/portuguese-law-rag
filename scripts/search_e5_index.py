"""
Query a built E5 index (embeddings.f32.npy + metadata.jsonl).

Uses the same model and "query: " prefix as embed_laws.py.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from src.retrieval.embeddings import query_text


def load_metadata(path: Path) -> list[dict]:
    rows = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def main() -> None:
    default_index = _PROJECT_ROOT / "data" / "indexes" / "e5_index"
    p = argparse.ArgumentParser(description="Search E5 law embedding index")
    p.add_argument(
        "--index-dir",
        type=Path,
        default=default_index,
    )
    p.add_argument("--query", "-q", required=True, help="Search query in Portuguese")
    p.add_argument("--top-k", "-k", type=int, default=5)
    p.add_argument(
        "--model",
        default="intfloat/multilingual-e5-large",
        help="Must match embed_laws.py --model",
    )
    args = p.parse_args()

    import torch
    from sentence_transformers import SentenceTransformer

    idx_dir: Path = args.index_dir
    npy_path = idx_dir / "embeddings.f32.npy"
    meta_path = idx_dir / "metadata.jsonl"
    if not npy_path.is_file() or not meta_path.is_file():
        raise SystemExit(f"Run scripts/embed_laws.py first; missing index under {idx_dir}")

    mat = np.load(npy_path)
    meta = load_metadata(meta_path)
    if mat.shape[0] != len(meta):
        raise SystemExit(
            f"Row mismatch: embeddings {mat.shape[0]} vs metadata {len(meta)}"
        )

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = SentenceTransformer(args.model, device=device)
    qv = model.encode(
        [query_text(args.query)],
        normalize_embeddings=True,
        convert_to_numpy=True,
    ).astype(np.float32)[0]

    scores = mat @ qv
    top_idx = np.argsort(scores)[::-1][: args.top_k]

    print(f"Top {args.top_k} for: {args.query!r}\n")
    for rank, i in enumerate(top_idx, start=1):
        m = meta[int(i)]
        src = m.get("source_csv", "?")
        fn = m.get("filename", "?")
        preview = (m.get("text") or "")[:400].replace("\n", " ")
        print(f"--- {rank}  score={scores[i]:.4f}  {src} / {fn}")
        print(preview + ("…" if len(m.get("text") or "") > 400 else ""))
        print()


if __name__ == "__main__":
    main()
