"""
Build a persistent ChromaDB index from a CSV (e5 + metadata), and a BM25 sidecar
for hybrid retrieval (see law_retrieval.retrieve_hybrid).

Defaults match the Kaggle-style pipeline: prefer `summary` when present, else `text`.

Usage:
  python scripts/build_chroma_law_db.py --csv path/to/table.csv
  python scripts/build_chroma_law_db.py --csv data/raw/laws/tokens_df.csv --text-column summary
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import chromadb
import pandas as pd
from sentence_transformers import SentenceTransformer
from tqdm import tqdm

from src.retrieval.embeddings import PASSAGE_PREFIX


def _uses_e5_passage_prefix(model: str) -> bool:
    return model.startswith("intfloat/") and "e5" in model.lower()


def pick_text_column(df: pd.DataFrame, explicit: str | None) -> str:
    if explicit:
        if explicit not in df.columns:
            raise SystemExit(f"Column {explicit!r} not in CSV")
        return explicit
    if "summary" in df.columns:
        non_null = df["summary"].notna() & (df["summary"].astype(str).str.strip() != "")
        if non_null.any():
            return "summary"
    if "text" in df.columns:
        return "text"
    raise SystemExit("Could not infer text column; pass --text-column")


def main() -> None:
    root = _PROJECT_ROOT
    default_db = root / "data" / "indexes" / "chroma_db"

    p = argparse.ArgumentParser(
        description="Embed CSV into Chroma (default: Serafim PT; use --model for E5 or others)"
    )
    p.add_argument(
        "--csv",
        type=Path,
        default=None,
        help="Input CSV (default: df_organized.csv if it exists)",
    )
    p.add_argument("--text-column", default=None, help="Force column for body text")
    p.add_argument(
        "--db-path",
        type=Path,
        default=default_db,
        help="Chroma persistent directory",
    )
    p.add_argument("--collection", default="portuguese_law")
    p.add_argument(
        "--model",
        default="PORTULAN/serafim-335m-portuguese-pt-sentence-encoder",
    )
    p.add_argument(
        "--cache-folder",
        type=Path,
        default=None,
        help="Hugging Face cache (default: <repo>/models/hf)",
    )
    p.add_argument("--batch-embed", type=int, default=32)
    p.add_argument("--batch-chroma", type=int, default=500)
    args = p.parse_args()

    csv_path = args.csv
    if csv_path is None:
        candidate = root / "df_organized.csv"
        csv_path = candidate if candidate.is_file() else None
    if csv_path is None or not csv_path.is_file():
        fallback = root / "data" / "raw" / "laws" / "tokens_df.csv"
        csv_path = fallback if fallback.is_file() else None
    if csv_path is None or not csv_path.is_file():
        raise SystemExit(
            "Pass --csv path to your table (e.g. df_organized.csv or data/raw/laws/tokens_df.csv)."
        )

    df = pd.read_csv(csv_path, encoding="utf-8", low_memory=False)
    col = pick_text_column(df, args.text_column)

    # Drop rows with empty body
    mask = df[col].notna() & (df[col].astype(str).str.strip() != "")
    df = df.loc[mask].reset_index(drop=True)
    if len(df) == 0:
        raise SystemExit(f"No non-empty values in column {col!r}")

    raw_texts = [str(x).strip() for x in df[col].tolist()]
    if _uses_e5_passage_prefix(args.model):
        passages = [PASSAGE_PREFIX + t for t in raw_texts]
    else:
        passages = list(raw_texts)

    import torch

    device = "cuda" if torch.cuda.is_available() else "cpu"
    cache = args.cache_folder or (root / "models" / "hf")
    cache.mkdir(parents=True, exist_ok=True)
    print(f"Loading {args.model} on {device} …")
    model = SentenceTransformer(args.model, device=device, cache_folder=str(cache))

    print("Embedding corpus…")
    embeddings = model.encode(
        passages,
        batch_size=args.batch_embed,
        show_progress_bar=True,
        normalize_embeddings=True,
    )

    args.db_path.mkdir(parents=True, exist_ok=True)
    client = chromadb.PersistentClient(path=str(args.db_path))
    coll_name = args.collection
    try:
        client.delete_collection(coll_name)
    except Exception:
        pass

    collection = client.create_collection(
        name=coll_name,
        metadata={"hnsw:space": "cosine"},
    )

    metadatas = []
    for _, row in df.iterrows():
        metadatas.append(
            {
                "topic": str(row.get("Topic", "") or ""),
                "website": str(row.get("website", "") or ""),
                "year": str(row.get("year", "") or ""),
                "filename": str(row.get("filename", "") or ""),
                "folder": str(row.get("folder", "") or ""),
            }
        )

    ids = [str(i) for i in range(len(df))]
    BATCH = args.batch_chroma

    for i in tqdm(range(0, len(df), BATCH), desc="Chroma upsert"):
        sl = slice(i, i + BATCH)
        collection.add(
            ids=ids[sl],
            embeddings=embeddings[sl].tolist(),
            documents=passages[sl],
            metadatas=metadatas[sl],
        )

    sidecar_path = args.db_path / "bm25_sidecar.jsonl"
    with sidecar_path.open("w", encoding="utf-8") as f:
        for i, (raw, meta) in enumerate(zip(raw_texts, metadatas)):
            rec = {"id": str(i), "text": raw, "metadata": meta}
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    cfg = {
        "model": args.model,
        "device": device,
        "source_csv": str(csv_path.resolve()),
        "text_column": col,
        "collection": coll_name,
        "num_docs": len(df),
        "embedding_dim": int(embeddings.shape[1]),
    }
    (args.db_path / "chroma_build_config.json").write_text(
        json.dumps(cfg, indent=2), encoding="utf-8"
    )

    print(f"Stored {collection.count()} documents in {args.db_path}")
    print(f"BM25 sidecar -> {sidecar_path}")


if __name__ == "__main__":
    main()
