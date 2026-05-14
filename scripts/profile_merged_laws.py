"""
Scan merged_laws.csv (chunked) and write JSON summary for dashboards / Canvas.

Usage (from repo root):
  python scripts/profile_merged_laws.py
  python scripts/profile_merged_laws.py --csv path/to.csv --out data/processed/foo.json
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))


def main() -> None:
    root = _PROJECT_ROOT
    p = argparse.ArgumentParser()
    p.add_argument(
        "--csv",
        type=Path,
        default=root / "data" / "raw" / "laws" / "merged_laws.csv",
    )
    p.add_argument(
        "--out",
        type=Path,
        default=root / "data" / "processed" / "merged_laws_analysis.json",
    )
    p.add_argument("--chunksize", type=int, default=2000)
    args = p.parse_args()

    if not args.csv.is_file():
        raise SystemExit(f"Missing CSV: {args.csv}")

    usecols = [
        "Topic",
        "filename",
        "folder",
        "is_empty",
        "summary",
        "text",
        "tokens",
        "website",
        "year",
    ]

    topic_ct: Counter[str] = Counter()
    year_ct: Counter[str] = Counter()
    website_ct: Counter[str] = Counter()
    folder_ct: Counter[str] = Counter()
    empty_flag_ct: Counter[str] = Counter()
    n_rows = 0
    summary_nonempty = 0
    text_lens: list[int] = []
    token_vals: list[float] = []

    reader = pd_read_chunks(args.csv, usecols, args.chunksize)
    for chunk in reader:
        n_rows += len(chunk)
        for t in chunk["Topic"].fillna("").astype(str).str.strip():
            topic_ct[t or "(blank)"] += 1
        for y in chunk["year"].fillna("").astype(str).str.strip():
            year_ct[y or "(blank)"] += 1
        for w in chunk["website"].fillna("").astype(str).str.strip():
            website_ct[w or "(blank)"] += 1
        for f in chunk["folder"].fillna("").astype(str).str.strip():
            top = (f.split("/")[0] if f else "") or "(blank)"
            folder_ct[top] += 1
        for v in chunk["is_empty"].fillna("").astype(str).str.strip():
            empty_flag_ct[v or "(blank)"] += 1
        sm = chunk["summary"].fillna("").astype(str).str.strip()
        summary_nonempty += int(sm.ne("").sum())
        tx = chunk["text"].fillna("").astype(str)
        text_lens.extend(int(len(s)) for s in tx)
        tok = chunk["tokens"]
        for x in tok:
            try:
                if x is None or (isinstance(x, float) and x != x):
                    continue
                token_vals.append(float(x))
            except (TypeError, ValueError):
                pass

    def pctile(sorted_vals: list[int], q: float) -> int:
        if not sorted_vals:
            return 0
        i = min(len(sorted_vals) - 1, max(0, int(round(q * (len(sorted_vals) - 1)))))
        return sorted_vals[i]

    text_lens_sorted = sorted(text_lens)

    def top_n(ct: Counter[str], n: int) -> list[dict[str, int | str]]:
        return [{"label": k, "count": int(v)} for k, v in ct.most_common(n)]

    out = {
        "source_csv": str(args.csv.resolve()),
        "n_rows": n_rows,
        "summary_nonempty_count": int(summary_nonempty),
        "summary_nonempty_pct": round(100.0 * summary_nonempty / n_rows, 2) if n_rows else 0.0,
        "text_chars": {
            "min": min(text_lens) if text_lens else 0,
            "max": max(text_lens) if text_lens else 0,
            "mean": round(sum(text_lens) / len(text_lens), 1) if text_lens else 0.0,
            "p50": pctile(text_lens_sorted, 0.50),
            "p90": pctile(text_lens_sorted, 0.90),
            "p95": pctile(text_lens_sorted, 0.95),
        },
        "tokens_numeric": {
            "count": len(token_vals),
            "mean": round(sum(token_vals) / len(token_vals), 2) if token_vals else None,
            "min": min(token_vals) if token_vals else None,
            "max": max(token_vals) if token_vals else None,
        },
        "topics_top": top_n(topic_ct, 20),
        "years_top": top_n(year_ct, 15),
        "websites_top": top_n(website_ct, 12),
        "folder_roots_top": top_n(folder_ct, 12),
        "is_empty_values": top_n(empty_flag_ct, 5),
        "unique_topics": len(topic_ct),
        "unique_years": len(year_ct),
    }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Wrote {args.out} ({n_rows} rows)")


def pd_read_chunks(csv: Path, usecols: list[str], chunksize: int):
    import pandas as pd

    return pd.read_csv(
        csv,
        encoding="utf-8",
        low_memory=False,
        usecols=lambda c: c in usecols,
        chunksize=chunksize,
    )


if __name__ == "__main__":
    main()
