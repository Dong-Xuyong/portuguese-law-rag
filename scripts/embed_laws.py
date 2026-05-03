"""
Build dense embeddings for Portuguese law CSVs using intfloat/multilingual-e5-large.

E5 retrieval convention (required for best quality):
  - Index / documents: prefix with "passage: "
  - Search queries:     prefix with "query: "

Outputs under --out (default: data/indexes/e5_index):
  - embeddings.f32.npy   — float32 matrix (n_chunks, dim), L2-normalized
  - metadata.jsonl       — one JSON object per line (text, source, labels, …)
  - build_config.json    — model id, chunking, source files
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from src.retrieval.embeddings import PASSAGE_PREFIX, QUERY_PREFIX


def chunk_text(text: str, size: int, overlap: int) -> list[str]:
    """Character-based windows; keeps legal RAG simple. size ~2k chars ≈ safe for 512 token models."""
    if text is None or (isinstance(text, float) and np.isnan(text)):
        return []
    s = str(text).strip()
    if not s:
        return []
    chunks: list[str] = []
    start = 0
    n = len(s)
    while start < n:
        end = min(start + size, n)
        piece = s[start:end]
        if piece.strip():
            chunks.append(piece)
        if end >= n:
            break
        start = end - overlap
    return chunks


def row_metadata(row: pd.Series, source_csv: str, row_idx: int, chunk_idx: int) -> dict:
    """Serialize one chunk’s metadata; only include columns that exist."""
    base = {
        "source_csv": source_csv,
        "row_index": row_idx,
        "chunk_index": chunk_idx,
        "folder": _clean_scalar(row.get("folder")),
        "filename": _clean_scalar(row.get("filename")),
    }
    optional = ["is_empty", "year", "website", "Topic", "tokens", "summary"]
    for k in optional:
        if k in row.index:
            base[k] = _clean_scalar(row[k])
    base["text"] = ""  # filled by caller
    return base


def _clean_scalar(v) -> str | int | float | bool | None:
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return None
    if isinstance(v, (np.integer, np.floating)):
        return v.item()
    return v


def load_csv(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, encoding="utf-8", low_memory=False)


def iter_chunks_from_dataframe(
    df: pd.DataFrame,
    source_name: str,
    chunk_size: int,
    overlap: int,
    text_col: str = "text",
) -> tuple[list[str], list[dict]]:
    passages: list[str] = []
    meta: list[dict] = []
    if text_col not in df.columns:
        return passages, meta

    for row_idx, row in df.iterrows():
        raw = row.get(text_col)
        parts = chunk_text(raw, chunk_size, overlap)
        for c_i, piece in enumerate(parts):
            m = row_metadata(row, source_name, int(row_idx), c_i)
            m["text"] = piece
            passages.append(PASSAGE_PREFIX + piece)
            meta.append(m)
    return passages, meta


def parse_args() -> argparse.Namespace:
    root = _PROJECT_ROOT
    p = argparse.ArgumentParser(description="Embed Laws CSVs with multilingual-e5-large")
    p.add_argument(
        "--laws-dir",
        type=Path,
        default=root / "data" / "raw" / "laws",
        help="Directory containing CSV files",
    )
    p.add_argument(
        "--out",
        type=Path,
        default=root / "data" / "indexes" / "e5_index",
        help="Output directory for npy + jsonl",
    )
    p.add_argument(
        "--glob",
        default="*.csv",
        help="Which files under laws-dir to include",
    )
    p.add_argument(
        "--exclude",
        nargs="*",
        default=["tokens_df.csv"],
        help="Basenames to skip (e.g. derived tables)",
    )
    p.add_argument("--chunk-size", type=int, default=2000, help="Characters per chunk")
    p.add_argument("--chunk-overlap", type=int, default=200, help="Character overlap")
    p.add_argument("--batch-size", type=int, default=16, help="Encode batch size")
    p.add_argument(
        "--max-chunks",
        type=int,
        default=None,
        help="Stop after this many chunks total (debug)",
    )
    p.add_argument(
        "--model",
        default="intfloat/multilingual-e5-large",
        help="sentence-transformers model id",
    )
    return p.parse_args()


def main() -> None:
    args = parse_args()
    try:
        import torch
        from sentence_transformers import SentenceTransformer
    except ImportError as e:
        raise SystemExit(
            "Missing dependencies. Run: pip install -r requirements.txt"
        ) from e

    laws_dir: Path = args.laws_dir
    if not laws_dir.is_dir():
        raise SystemExit(f"Laws directory not found: {laws_dir}")

    csv_paths = sorted(laws_dir.glob(args.glob))
    exclude = set(args.exclude or [])
    csv_paths = [p for p in csv_paths if p.name not in exclude]
    if not csv_paths:
        raise SystemExit(f"No CSV files matched under {laws_dir}")

    all_passages: list[str] = []
    all_meta: list[dict] = []

    for csv_path in csv_paths:
        df = load_csv(csv_path)
        if "text" not in df.columns:
            continue
        pw, mw = iter_chunks_from_dataframe(
            df,
            csv_path.name,
            args.chunk_size,
            args.chunk_overlap,
        )
        all_passages.extend(pw)
        all_meta.extend(mw)
        if args.max_chunks is not None and len(all_passages) >= args.max_chunks:
            break

    if args.max_chunks is not None:
        all_passages = all_passages[: args.max_chunks]
        all_meta = all_meta[: args.max_chunks]

    if not all_passages:
        raise SystemExit("No text chunks produced (missing 'text' column or empty data).")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Loading {args.model} on {device} …")
    model = SentenceTransformer(args.model, device=device)

    embeddings_list: list[np.ndarray] = []
    batch_size = args.batch_size
    for start in tqdm(range(0, len(all_passages), batch_size), desc="Encoding"):
        batch = all_passages[start : start + batch_size]
        emb = model.encode(
            batch,
            batch_size=batch_size,
            show_progress_bar=False,
            normalize_embeddings=True,
            convert_to_numpy=True,
        )
        embeddings_list.append(emb.astype(np.float32))

    mat = np.vstack(embeddings_list)
    out_dir: Path = args.out
    out_dir.mkdir(parents=True, exist_ok=True)

    npy_path = out_dir / "embeddings.f32.npy"
    meta_path = out_dir / "metadata.jsonl"
    cfg_path = out_dir / "build_config.json"

    np.save(npy_path, mat)
    with meta_path.open("w", encoding="utf-8") as f:
        for m in all_meta:
            f.write(json.dumps(m, ensure_ascii=False) + "\n")

    cfg = {
        "model": args.model,
        "device": device,
        "embedding_dim": int(mat.shape[1]),
        "num_chunks": int(mat.shape[0]),
        "chunk_size_chars": args.chunk_size,
        "chunk_overlap_chars": args.chunk_overlap,
        "passage_prefix": PASSAGE_PREFIX.strip(),
        "query_prefix": QUERY_PREFIX.strip(),
        "laws_dir": str(laws_dir),
        "sources": [p.name for p in csv_paths],
        "excluded": sorted(exclude),
        "built_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    cfg_path.write_text(json.dumps(cfg, indent=2), encoding="utf-8")

    print(f"Wrote {mat.shape[0]} x {mat.shape[1]} embeddings → {npy_path}")
    print(f"Metadata → {meta_path}")
    print(f"Config → {cfg_path}")


if __name__ == "__main__":
    main()
