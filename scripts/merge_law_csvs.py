"""
Merge tokens_df.csv and final_topic_df.csv on (folder, filename), preferring tokens_df.

Semantics match notebooks/05_build_chroma_bge_m3.ipynb: pad summary/tokens on the
final-topic side, concat with tokens first, drop_duplicates(keep="first").

Usage:
  python scripts/merge_law_csvs.py
  python scripts/merge_law_csvs.py --chunksize 50000
  python scripts/merge_law_csvs.py --out data/raw/laws/merged_laws.csv --include-origin
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

_PROJECT_ROOT = Path(__file__).resolve().parents[1]

DEDUPE_SUBSET = ["folder", "filename"]


def _default_paths() -> tuple[Path, Path, Path]:
    raw = _PROJECT_ROOT / "data" / "raw" / "laws"
    return raw / "tokens_df.csv", raw / "final_topic_df.csv", raw / "merged_laws.csv"


def _prepare_tokens(tokens_df: pd.DataFrame, include_origin: bool) -> pd.DataFrame:
    if include_origin:
        return tokens_df.assign(_origin="tokens_df")
    return tokens_df


def _prepare_final_like_tokens(
    final_df: pd.DataFrame, tokens_df: pd.DataFrame, include_origin: bool
) -> pd.DataFrame:
    out = final_df.copy()
    if "summary" not in out.columns:
        out["summary"] = ""
    if "tokens" not in out.columns:
        out["tokens"] = ""
    if include_origin:
        out = out.assign(_origin="final_topic_df")
    for col in tokens_df.columns:
        if col not in out.columns:
            out[col] = ""
    return out[tokens_df.columns]


def merge_chunked_final(
    tokens_path: Path, final_path: Path, chunksize: int, include_origin: bool
) -> tuple[pd.DataFrame, int, int, int]:
    """Load tokens fully; stream final CSV; drop final rows whose key exists in tokens."""
    tokens_df = pd.read_csv(tokens_path, encoding="utf-8", low_memory=False)
    n_tokens = len(tokens_df)
    for name, df in (("tokens", tokens_df),):
        missing = [c for c in DEDUPE_SUBSET if c not in df.columns]
        if missing:
            raise SystemExit(f"{name} CSV missing columns: {missing}")
    if "summary" not in tokens_df.columns:
        raise SystemExit("tokens CSV is expected to include a 'summary' column")

    tokens_df = _prepare_tokens(tokens_df, include_origin)
    tok_mi = pd.MultiIndex.from_arrays(
        [tokens_df["folder"], tokens_df["filename"]],
        names=["folder", "filename"],
    )

    final_parts: list[pd.DataFrame] = []
    rows_final_read = 0
    reader = pd.read_csv(
        final_path, encoding="utf-8", low_memory=False, chunksize=chunksize
    )
    for chunk in reader:
        rows_final_read += len(chunk)
        missing = [c for c in DEDUPE_SUBSET if c not in chunk.columns]
        if missing:
            raise SystemExit(f"final CSV chunk missing columns: {missing}")
        aligned = _prepare_final_like_tokens(chunk, tokens_df, include_origin)
        mi = pd.MultiIndex.from_arrays([aligned["folder"], aligned["filename"]])
        keep = ~mi.isin(tok_mi)
        kept = aligned.loc[keep].reset_index(drop=True)
        if len(kept):
            final_parts.append(kept)

    before = len(tokens_df) + rows_final_read
    if final_parts:
        final_only = pd.concat(final_parts, ignore_index=True, sort=False)
    else:
        final_only = pd.DataFrame(columns=tokens_df.columns)

    combined = pd.concat([tokens_df, final_only], ignore_index=True, sort=False)
    combined = combined.drop_duplicates(subset=DEDUPE_SUBSET, keep="first").reset_index(
        drop=True
    )
    col_order = sorted(combined.columns)
    combined = combined[col_order]
    return combined, before, rows_final_read, n_tokens


def merge_in_memory_explicit(
    tokens_path: Path, final_path: Path, include_origin: bool
) -> tuple[pd.DataFrame, int]:
    tokens_df = pd.read_csv(tokens_path, encoding="utf-8", low_memory=False)
    final_df = pd.read_csv(final_path, encoding="utf-8", low_memory=False)
    for name, df in (("tokens", tokens_df), ("final", final_df)):
        missing = [c for c in DEDUPE_SUBSET if c not in df.columns]
        if missing:
            raise SystemExit(f"{name} CSV missing columns: {missing}")
    if "summary" not in tokens_df.columns:
        raise SystemExit("tokens CSV is expected to include a 'summary' column")

    tokens_df = _prepare_tokens(tokens_df, include_origin)
    final_df = _prepare_final_like_tokens(final_df, tokens_df, include_origin)
    shared_cols = sorted(set(tokens_df.columns) & set(final_df.columns))
    combined = pd.concat(
        [tokens_df[shared_cols], final_df[shared_cols]],
        ignore_index=True,
        sort=False,
    )
    before = len(combined)
    combined = combined.drop_duplicates(subset=DEDUPE_SUBSET, keep="first").reset_index(
        drop=True
    )
    col_order = sorted(combined.columns)
    combined = combined[col_order]
    return combined, before


def main() -> None:
    default_tokens, default_final, default_out = _default_paths()
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tokens", type=Path, default=default_tokens, help="tokens_df.csv")
    p.add_argument("--final", type=Path, default=default_final, help="final_topic_df.csv")
    p.add_argument("--out", type=Path, default=default_out, help="merged CSV path")
    p.add_argument(
        "--include-origin",
        action="store_true",
        help="Add _origin column (tokens_df vs final_topic_df)",
    )
    p.add_argument(
        "--chunksize",
        type=int,
        default=None,
        metavar="N",
        help="Stream final CSV in chunks of N rows (lower peak RAM when overlap is high)",
    )
    args = p.parse_args()

    if not args.tokens.is_file():
        raise SystemExit(f"Missing tokens CSV: {args.tokens}")
    if not args.final.is_file():
        raise SystemExit(f"Missing final CSV: {args.final}")

    args.out.parent.mkdir(parents=True, exist_ok=True)

    if args.chunksize is not None:
        if args.chunksize < 1:
            raise SystemExit("--chunksize must be >= 1")
        combined, before_dedupe, rows_final_read, n_tokens = merge_chunked_final(
            args.tokens, args.final, args.chunksize, args.include_origin
        )
        after = len(combined)
        print(f"tokens rows:              {n_tokens:,}")
        print(f"final rows read (sum):    {rows_final_read:,}")
        print(f"rows before dedupe:       {before_dedupe:,}  (= len(tokens) + final rows read)")
        print(f"rows after dedupe:        {after:,}  (dropped {before_dedupe - after:,})")
    else:
        combined, before_dedupe = merge_in_memory_explicit(
            args.tokens, args.final, args.include_origin
        )
        after = len(combined)
        print(f"rows before dedupe:       {before_dedupe:,}")
        print(f"rows after dedupe:        {after:,}  (dropped {before_dedupe - after:,})")

    if args.include_origin and "_origin" in combined.columns:
        print()
        print("Origin breakdown of kept rows:")
        print(combined["_origin"].value_counts(dropna=False).to_string())

    combined.to_csv(args.out, index=False, encoding="utf-8")
    print()
    print(f"Wrote {args.out}  ({after:,} rows)")


if __name__ == "__main__":
    main()
