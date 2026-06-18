"""
Run the TRIAVE single-case pipeline from the CLI (same logic as ``src.ui.triave_chain`` /
``notebooks/08_triave_single_case_chain_pdf.ipynb``).

Examples::

  python scripts/run_triave_case.py --case-file path/to/caso.txt
  python scripts/run_triave_case.py --case-text "Resumo do caso…"

Requires Ollama (see README), Chroma index under ``data/indexes/chroma_db``, and
optional LangChain / fpdf2 packages (installed automatically by ``triave_chain`` on first use).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from src.ui.triave_chain import run_triave  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description="TRIAVE: gerar rascunho (MD + PDF) a partir do texto do caso.")
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument(
        "--case-file",
        type=Path,
        help="Ficheiro UTF-8 com o texto completo do caso.",
    )
    src.add_argument(
        "--case-text",
        type=str,
        help="Texto do caso (alternativa a --case-file).",
    )
    ap.add_argument("--numero-processo", default="((indicar número))")
    ap.add_argument("--reclamante", default="((Reclamante))")
    ap.add_argument("--reclamado", default="((Reclamado))")
    ap.add_argument("--valor-processo", default="((valor))")
    ap.add_argument("--local-data", default="((Local e data))")
    ap.add_argument(
        "--ollama-model",
        default=None,
        help="Modelo Ollama (predefinição: variável OLLAMA_CHAT_MODEL ou gemma3:1b).",
    )
    args = ap.parse_args()

    if args.case_file is not None:
        case_text = args.case_file.read_text(encoding="utf-8")
    else:
        case_text = args.case_text or ""

    model = (args.ollama_model or "").strip() or None
    if model is None:
        import os

        model = (os.environ.get("OLLAMA_CHAT_MODEL") or "").strip() or "gemma3:1b"

    pdf_path, md_path, status = run_triave(
        case_text,
        numero_processo=args.numero_processo,
        reclamante=args.reclamante,
        reclamado=args.reclamado,
        valor_processo=args.valor_processo,
        local_data=args.local_data,
        ollama_model=model,
    )
    print(status)
    if not pdf_path or not md_path:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
