"""
TRIAVE legal decision drafting pipeline.

Aligned with ``notebooks/08_triave_single_case_chain_pdf.ipynb`` (PDF export,
provenance JSON, LangChain step order). Used by ``python -m src.ui.chat_gradio``
and ``scripts/run_triave_case.py``.

Public entry points::

    from src.ui.triave_chain import run_triave, triave_progress
    pdf_path, md_path, status = run_triave(case_text, ...)
    for status, md_preview, pdf_p, md_p, workflow_html, estado_detail in triave_progress(case_text, ...):
        ...

All processing is local-only: LawRetriever (Chroma + BM25) for retrieval,
Ollama (via ChatOllama) for generation, fpdf2 for PDF export.

Each LLM step in ``triave_progress`` uses ``(prompt | llm).stream(...)`` so the Gradio
Markdown preview can update while tokens arrive (throttle: ``TRIAVE_PREVIEW_STREAM_MIN_CHARS``,
``TRIAVE_PREVIEW_STREAM_MIN_INTERVAL_SEC``; see project README). The *Estado* textbox receives a
parallel view of the model output for the current step (capped by ``TRIAVE_ESTADO_MAX_CHARS``,
default ``12000``).
"""
from __future__ import annotations

import html
import json
import os
import re
import subprocess
import sys
import time
import warnings
from collections.abc import Iterator
from datetime import datetime
from pathlib import Path
from textwrap import dedent
from typing import Any

warnings.filterwarnings("ignore")

# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def _project_root() -> Path:
    here = Path(__file__).resolve()
    for candidate in [here, *here.parents]:
        if (candidate / "src" / "retrieval" / "law_retrieval.py").is_file():
            return candidate
    raise FileNotFoundError("Cannot locate project root")


ROOT = _project_root()


def _normalize_ws(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _clean_for_pdf(text: str) -> str:
    replacements = {
        "\u2018": "'",   "\u2019": "'",
        "\u201c": '"',   "\u201d": '"',
        "\u2013": "-",   "\u2014": "--",
        "\u2026": "...",
        "\u00ab": '"',   "\u00bb": '"',
        "\u2022": "-",
        "\u00b7": "-",
        "\u2015": "--",
        "\u0060": "'",
        "\u00a0": " ",
    }
    for ch, rep in replacements.items():
        text = text.replace(ch, rep)
    return text


def _split_long_pdf_line(s: str, limit: int = 8000) -> list[str]:
    """Avoid huge single-line ``multi_cell`` stalls; prefer breaking at spaces."""
    if len(s) <= limit:
        return [s]
    chunks: list[str] = []
    start = 0
    n = len(s)
    while start < n:
        end = min(start + limit, n)
        if end < n:
            cut = s.rfind(" ", start + limit // 2, end)
            if cut <= start:
                cut = end
            end = cut
        chunks.append(s[start:end].rstrip())
        start = end
        while start < n and s[start] == " ":
            start += 1
    return [c for c in chunks if c]


def _register_unicode_pdf_font(pdf: Any) -> str:
    """Return a font family with broad Unicode coverage (e.g. Euro); else core Helvetica."""
    family = "TriPdfUni"
    candidates: list[tuple[Path, Path | None]] = []
    windir = os.environ.get("WINDIR", "")
    if windir:
        fd = Path(windir) / "Fonts"
        candidates.append((fd / "arial.ttf", fd / "arialbd.ttf"))
        candidates.append((fd / "calibri.ttf", fd / "calibrib.ttf"))
    candidates.append(
        (
            Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"),
            Path("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"),
        )
    )
    candidates.append(
        (Path("/Library/Fonts/Arial.ttf"), Path("/Library/Fonts/Arial Bold.ttf"))
    )
    for regular, bold in candidates:
        if not regular.is_file():
            continue
        bold_use = bold if (bold is not None and bold.is_file()) else regular
        try:
            pdf.add_font(family, fname=str(regular))
            pdf.add_font(family, "B", fname=str(bold_use))
            return family
        except Exception:
            continue
    return "helvetica"


def _ensure_pkg(pkg_name: str, pip_spec: str) -> None:
    try:
        __import__(pkg_name)
    except ImportError:
        subprocess.check_call([sys.executable, "-m", "pip", "install", pip_spec, "-q"])


# ---------------------------------------------------------------------------
# chain templates (identical to notebook cell 8)
# ---------------------------------------------------------------------------

_INSTRUCTION = """
<<Contexto>>
Atua como uma juiza no contexto do sistema judicial, usando somente a informação fornecida,
sem recorrer a fontes externas, com a função de interpretar e aplicar as leis em casos específicos.

<<Estilo>>
- Formal e rigoroso.
- Em Português de Portugal.
- A linguagem é técnica e jurídica, mas suficientemente clara para ser compreendida pelos envolvidos.

<<Tom>>
Respeitoso, autoritário e objetivo.

<<Público-alvo>>
- Advogados.
- Partes envolvidas (réu e autor).
- Testemunhas.
- Júri.

<<Objetivo>>
Preencher tudo o que está dentro de "(())" e remover "(())" — não adicionar conclusão nem decisão.

<<Raciocínio e estrutura da resposta>>
Antes do texto final, siga exatamente esta estrutura em duas secções (cabeçalhos tal como indicados, numa linha cada um):
1) Linha com o cabeçalho: ### Raciocínio
   Nesse bloco: identifique os factos principais relevantes; indique diplomas ou artigos que considera aplicáveis (apenas com base na informação fornecida no pedido); explique sucintamente como vai substituir cada ((...)) pelo texto adequado.
2) Linha com o cabeçalho: ### Preenchimento
   De seguida, o texto único que cumpre o critério e o modelo abaixo, sem repetir o raciocínio, sem repetir estes cabeçalhos.

O conteúdo jurídico exigido pelo critério deve aparecer apenas após a linha ### Preenchimento.
"""

_C_SUMMARIO = """
Processo n.º ((indicar número))
Reclamante: ((Reclamante))
Reclamado: ((Reclamado))
((Indicar 4 ou 5 pontos que resumem a decisão))
"""

_C_RELATORIO = """
1.1 O reclamante apresentou inicialmente reclamação contra a reclamada pretendendo ((indicar o pedido
que o reclamante apresentou na reclamação inicial, O reclamante juntou x documentos e indicou x
testemunhas.))
1.2 A causa de pedir constante da reclamação inicial não foi objeto de alteração pelo que aqui se dá
por integralmente reproduzida para todos os efeitos legais.
1.3 A reclamada, nos termos do artigo 14º do Regulamento do Triave, ((indicar os termos da contestação
apresentada pela reclamada))
"""

_C_LETIGIO = """
((texto corrido sem título, alíneas e Conclusão, indicar a questão fundamental a decidir))
"""

_C_FUNDAMENTACAO = """
**Da Fundamentação de Facto**
**4.1 Factos Provados**
Atendendo às alegações fáticas do reclamante e da reclamada, aos elementos carreados para os autos,
consideram-se provados, de entre os que são essenciais para o objeto do litígio e para as questões
relevantes para a decisão da causa, os seguintes factos:
((indicar os factos que resultaram provados em alíneas a)...))
**4.2 Factos Não Provados**
((indicar os factos que resultaram não provados em alíneas a)...))
"""

_C_FUNDAMENTACAO_DIREITO = """
((Gerar o máximo de conteúdo possível sem título, alíneas e Conclusão, tudo detalhado.
Fundamentar com base na lei portuguesa e na jurisprudência dos tribunais arbitrais e judiciais
a decisão que se pretende tomar com indicação da relação contratual existente, o tipo de contrato
celebrado e quais os autores reconhecidos no direito do consumo português que têm a mesma posição.))
"""

_C_DECISAO = """
((sem título, alíneas e Conclusão, tudo detalhado e o texto escrito de forma mais detalhada possível.
1. Indicação da legislação
2. Indicação das decisões dos tribunais arbitrais e judiciais
3. Decisão do Tribunal de Justiça da União Europeia
4. Fundamentar com base nos artigos concretos da legislação aplicável e com base nas decisões
   da jurisprudência dos tribunais arbitrais e do Tribunal de Justiça da União Europeia.
5. Fornecer links com decisões tomadas pelos tribunais))
"""

_DEFAULT_MANUAL_SANADOR = dedent("""
## II. SANADOR (manual)
Nos termos do artigo 14.o do Regulamento do Triave as partes foram notificadas da data, hora e local
da audiência arbitral, precedida da tentativa de conciliação prevista no artigo 11.o do referido
regulamento.

[Completar manualmente os elementos processuais da audiência, presenças, competência e demais
questões prévias.]
""").strip()

_DEFAULT_MANUAL_MOTIVACAO = dedent("""
## V. Motivação (Manual)
Nos termos do artigo 396.o do Código Civil e do artigo 607.o n.o 5 do CPC, o Tribunal forma a sua
convicção pela apreciação livre e crítica da prova.

[Completar manualmente a motivação probatória detalhada com referência específica aos documentos
e declarações.]
""").strip()

_PREVIEW_INTRO = "## Geração sequencial\n\n"

_HUMAN_COT_REMINDER = (
    "\n\n---\nEstruture a sua resposta em duas partes, cada cabeçalho numa linha própria: "
    "primeiro ``### Raciocínio``, depois ``### Preenchimento`` com o texto final que cumpre o critério.\n"
)

_STEP_HEADINGS: tuple[tuple[str, str], ...] = (
    ("relatorio", "### I. Relatório"),
    ("letigio", "### III. Objeto do litígio"),
    ("fundamentacao", "### IV. Fundamentação (facto)"),
    ("fundamentacao_direito", "### VI. Fundamentação de direito"),
    ("decisao", "### VII. Decisão (rascunho)"),
    ("summario", "### Sumário (gerado por último)"),
)

_STEP_HEADING_BY_KEY: dict[str, str] = dict(_STEP_HEADINGS)

# Throttle Gradio preview updates during each TRIAVE ``ChatOllama.stream`` step.
_TRIAVE_PREVIEW_MIN_CHARS = max(1, int(os.environ.get("TRIAVE_PREVIEW_STREAM_MIN_CHARS", "160")))
_TRIAVE_PREVIEW_MIN_INTERVAL = float(os.environ.get("TRIAVE_PREVIEW_STREAM_MIN_INTERVAL_SEC", "0.04"))
_TRIAVE_ESTADO_MAX_CHARS = max(4000, int(os.environ.get("TRIAVE_ESTADO_MAX_CHARS", "12000")))


# ---------------------------------------------------------------------------
# pipeline helpers
# ---------------------------------------------------------------------------

def _ensure_langchain_and_fpdf() -> None:
    for pkg, spec in [
        ("langchain_community", "langchain-community>=0.3"),
        ("langchain_core",      "langchain-core>=0.3"),
    ]:
        _ensure_pkg(pkg, spec)
    _ensure_pkg("fpdf", "fpdf2")


def _coerce_llm_text(val: Any) -> str:
    if val is None:
        return ""
    if hasattr(val, "content"):
        content = getattr(val, "content", None)
        if isinstance(content, str):
            return content
        if content is not None:
            return str(content)
    return str(val)


def _stream_chunk_content(chunk: Any) -> str:
    """Extract text from a streamed chat chunk (e.g. ``AIMessageChunk``)."""
    if chunk is None:
        return ""
    c = getattr(chunk, "content", None)
    if isinstance(c, str):
        return c
    if isinstance(c, list):
        parts: list[str] = []
        for block in c:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict) and block.get("type") == "text":
                parts.append(str(block.get("text") or ""))
        return "".join(parts)
    if c is not None:
        return str(c)
    return ""


def _merge_stream_piece(acc: str, piece: str) -> str:
    """Append a delta or replace with cumulative text when the backend sends full prefix each time."""
    if not piece:
        return acc
    if acc and piece.startswith(acc):
        return piece
    return acc + piece


_RE_HEAD_RAC = re.compile(r"^\s*#{1,3}\s*Racioc[ií]nio\s*$", re.MULTILINE | re.IGNORECASE)
_RE_HEAD_PRE = re.compile(r"^\s*#{1,3}\s*Preenchimento\s*$", re.MULTILINE | re.IGNORECASE)
_RE_LEGALISH_LINE = re.compile(
    r"^(\*\*|\d+\.\d|\(\(|#{1,3}\s|I\.|II\.|III\.|IV\.|V\.|VI\.|VII\.)",
    re.IGNORECASE,
)


def _strip_orphan_raciocinio_block(text: str) -> str:
    """When there is no ``### Preenchimento`` line but output starts with ``### Raciocínio``,
    drop that heading and following lines until a line that looks like legal drafting (or cap).
    If nothing legal-looking remains, keep text after the heading line only (never return empty
    when the model produced non-empty output).
    """
    lines = text.replace("\r\n", "\n").replace("\r", "\n").strip().split("\n")
    if not lines:
        return ""
    if not _RE_HEAD_RAC.match((lines[0] or "").strip()):
        return text.strip()
    i = 1
    n_skipped = 0
    while i < len(lines) and n_skipped < 64:
        s = (lines[i] or "").strip()
        if not s:
            i += 1
            continue
        if _RE_LEGALISH_LINE.match(s):
            break
        i += 1
        n_skipped += 1
    remainder = "\n".join(lines[i:]).strip()
    if remainder:
        return remainder
    return "\n".join(lines[1:]).strip()


def _split_cot_and_fill(raw: str) -> tuple[str, str]:
    """Split model output into (raciocínio, preenchimento).

    Expects optional ``### Raciocínio`` then ``### Preenchimento`` (``#``/``##`` allowed).
    If there is no ``### Preenchimento`` line: returns ``("", text)`` after normalising; if the
    output begins with ``### Raciocínio``, applies :func:`_strip_orphan_raciocinio_block` so CoT
    headings and meta lines do not leak into exported sections. Otherwise the full text is kept
    as preenchimento (fallback for models that ignore headings entirely).
    """
    if raw is None:
        return "", ""
    text = raw.replace("\r\n", "\n").replace("\r", "\n").strip()
    if not text:
        return "", ""
    pre_m = _RE_HEAD_PRE.search(text)
    if not pre_m:
        lines0 = (text.split("\n", 1)[0] or "").strip()
        if lines0 and _RE_HEAD_RAC.match(lines0):
            return "", _strip_orphan_raciocinio_block(text)
        return "", text
    fill = text[pre_m.end() :].lstrip("\n").strip()
    rac_m = _RE_HEAD_RAC.search(text)
    if rac_m is not None and rac_m.start() < pre_m.start():
        reasoning = text[rac_m.end() : pre_m.start()].strip()
    else:
        reasoning = text[: pre_m.start()].strip()
    return reasoning, fill


def _preview_step_markdown(cot: str, preenchimento: str) -> str:
    """Markdown/HTML for sequential preview: collapsible raciocínio + body."""
    cot = (cot or "").strip()
    body = (preenchimento or "").strip()
    parts: list[str] = []
    if cot:
        esc = html.escape(cot, quote=True)
        parts.append(
            '<details open>\n<summary>Raciocínio (passo)</summary>\n\n'
            f"<pre>{esc}</pre>\n\n</details>\n\n"
        )
    parts.append(body if body else "_(em branco)_")
    return "".join(parts)


def _estado_streaming_body(raw: str) -> str:
    """Plain-text body for the *Estado* box while tokens arrive (raciocínio + optional partial fill)."""
    if not (raw or "").strip():
        return "A aguardar tokens do modelo…"
    t = raw.replace("\r\n", "\n").replace("\r", "\n")
    pre_m = _RE_HEAD_PRE.search(t)
    if pre_m:
        head = t[: pre_m.end()].strip()
        tail = t[pre_m.end() :].lstrip("\n").strip()
        if not tail:
            return head
        if len(tail) > 7000:
            tail = tail[:7000] + "\n…(truncado)"
        return f"{head}\n\n--- Preenchimento (parcial) ---\n{tail}"
    return t.strip()


def _format_triave_estado_loading(headline: str, raw_stream: str) -> str:
    body = _estado_streaming_body(raw_stream)
    cap = _TRIAVE_ESTADO_MAX_CHARS
    if len(body) > cap:
        body = body[:cap] + "\n…(truncado no painel Estado)"
    return f"[A carregar]\n{headline}\n{'=' * 44}\n{body}"


def _format_triave_estado_retrieval(
    n_hits: int,
    retrieval_mode: str,
    ctx_len: int,
    conteudo_chars: int,
) -> str:
    return (
        f"[A carregar] Recuperação local\n{'=' * 44}\n"
        f"A consultar o índice com base no caso ({conteudo_chars} caracteres no texto do caso).\n"
        f"Excertos recuperados: {n_hits} · modo: {retrieval_mode}\n"
        f"Tamanho do contexto agregado passado ao modelo: {ctx_len} caracteres."
    )


def _format_triave_estado_step_done(label: str, rac: str, fill: str) -> str:
    rac_s = (rac or "").strip() or "(Sem bloco explícito de raciocínio após o parse.)"
    fill_s = (fill or "").strip() or "(Preenchimento vazio.)"
    if len(fill_s) > 9000:
        fill_s = fill_s[:9000] + "\n…(truncado)"
    body = f"### Raciocínio\n{rac_s}\n\n### Preenchimento\n{fill_s}"
    cap = _TRIAVE_ESTADO_MAX_CHARS
    if len(body) > cap:
        body = body[:cap] + "\n…(truncado no painel Estado)"
    return f"[Passo concluído]\n{label}\n{'=' * 44}\n{body}"


def _fmt_duration(seconds: float) -> str:
    if seconds < 0.1:
        return f"{seconds * 1000.0:.1f} ms"
    return f"{seconds:.3f} s"


def _render_workflow_html(
    completed: list[tuple[str, float]],
    running: str | None,
    *,
    show_total: bool = False,
) -> str:
    """Compact workflow panel: step label (left) and duration (right), Dify-style."""
    lines: list[str] = [
        '<div class="triave-workflow">',
        '<div class="triave-workflow-title">Fluxo e tempos</div>',
    ]
    for label, sec in completed:
        safe = html.escape(label, quote=True)
        lines.append(
            '<div class="triave-workflow-row">'
            f'<span class="triave-workflow-label">&#10003; {safe}</span>'
            f'<span class="triave-workflow-time">{html.escape(_fmt_duration(sec), quote=True)}</span>'
            "</div>"
        )
    if running:
        rs = html.escape(running, quote=True)
        lines.append(
            '<div class="triave-workflow-row triave-workflow-row-active">'
            f'<span class="triave-workflow-label">&#8230; {rs}</span>'
            '<span class="triave-workflow-time">em curso&#8230;</span>'
            "</div>"
        )
    if show_total and completed and running is None:
        total = sum(sec for _, sec in completed)
        lines.append(
            '<div class="triave-workflow-row triave-workflow-row-total">'
            '<span class="triave-workflow-label">Total</span>'
            f'<span class="triave-workflow-time">{html.escape(_fmt_duration(total), quote=True)}</span>'
            "</div>"
        )
    lines.append("</div>")
    return "".join(lines)


TRIAVE_WORKFLOW_IDLE_HTML = (
    '<div class="triave-workflow triave-workflow-empty">'
    '<div class="triave-workflow-title">Fluxo e tempos</div>'
    "<p>Aguardando execução.</p></div>"
)


def _join_preview_sections(sections: list[tuple[str, str]]) -> str:
    blocks: list[str] = []
    for h, v in sections:
        body = (v or "").strip()
        blocks.append(f"{h}\n\n{body if body else '_(em branco)_'}")
    return _PREVIEW_INTRO + "\n\n---\n\n".join(blocks)


def _assemble_final_markdown(
    *,
    numero_processo: str,
    reclamante: str,
    reclamado: str,
    valor_processo: str,
    local_data: str,
    sanador_block: str,
    motivacao_block: str,
    ans_sumario: str,
    ans_relatorio: str,
    ans_letigio: str,
    ans_fundamentacao: str,
    ans_fundamentacao_direito: str,
    ans_decisao: str,
    retrieval_context: str,
) -> str:
    return f"""# Decisão Arbitral (Rascunho)

Processo n.o {numero_processo}

Reclamante: {reclamante}

Reclamado: {reclamado}

## Sumário
{ans_sumario}

## I. Relatório
{ans_relatorio}

{sanador_block}

## III. Objeto do Litígio
{ans_letigio}

## IV. Fundamentação
{ans_fundamentacao}

{motivacao_block}

## VI. Fundamentação de Direito
{ans_fundamentacao_direito}

## Informação recuperada (excertos locais)
{retrieval_context[:3000]}

## VII. Decisão
{ans_decisao}

_O valor do processo fixa-se em {valor_processo}._

_Não há lugar a condenação em custas por as mesmas não serem devidas nos termos do artigo 16.o do regulamento do Triave._

_Notifique-se as partes com cópia da decisão, depositando-se original da mesma nos termos e para os efeitos do regulamento do Triave._

{local_data}
""".strip()


def _write_triave_provenance(
    output_dir: Path,
    base_name: str,
    *,
    ollama_base: str,
    ollama_model: str,
    retrieval_mode: str,
    retriever: Any,
    n_hits: int,
    chain_steps: list[str],
) -> str:
    payload = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "ollama_base_url": ollama_base,
        "ollama_chat_model": ollama_model,
        "retrieval_mode": retrieval_mode,
        "retriever_db_path": str(getattr(retriever, "_db_path", "unknown")),
        "hits": n_hits,
        "chain_steps": chain_steps,
        "module": "src.ui.triave_chain",
        "reference_notebook": "notebooks/08_triave_single_case_chain_pdf.ipynb",
    }
    prov_path = output_dir / f"{base_name}_provenance.json"
    prov_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return str(prov_path)


def _write_markdown_and_pdf(final_markdown: str) -> tuple[str, str, str]:
    from fpdf import FPDF  # type: ignore[import]
    from fpdf.enums import XPos, YPos  # type: ignore[import]

    output_dir = ROOT / "outputs" / "decisions"
    output_dir.mkdir(parents=True, exist_ok=True)

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    base_name = f"triave_single_case_{stamp}"
    md_path = output_dir / f"{base_name}.md"
    pdf_path = output_dir / f"{base_name}.pdf"

    md_path.write_text(final_markdown, encoding="utf-8")

    pdf = FPDF()
    pdf.set_auto_page_break(auto=True, margin=12)
    pdf.add_page()
    pdf_font = _register_unicode_pdf_font(pdf)
    pdf.set_font(pdf_font, size=11)
    mc_kw: dict[str, Any] = {"wrapmode": "WORD", "new_x": XPos.LMARGIN, "new_y": YPos.NEXT}

    for raw_line in final_markdown.splitlines():
        line = _clean_for_pdf(raw_line.rstrip())
        if not line:
            pdf.ln(4)
            continue
        if line.startswith("# "):
            pdf.set_font(pdf_font, "B", 15)
            for part in _split_long_pdf_line(line[2:]):
                pdf.multi_cell(0, 8, part, **mc_kw)
            pdf.set_font(pdf_font, size=11)
        elif line.startswith("## "):
            pdf.set_font(pdf_font, "B", 13)
            for part in _split_long_pdf_line(line[3:]):
                pdf.multi_cell(0, 7, part, **mc_kw)
            pdf.set_font(pdf_font, size=11)
        elif line.startswith("### "):
            pdf.set_font(pdf_font, "B", 12)
            for part in _split_long_pdf_line(line[4:]):
                pdf.multi_cell(0, 6, part, **mc_kw)
            pdf.set_font(pdf_font, size=11)
        else:
            for part in _split_long_pdf_line(line):
                pdf.multi_cell(0, 6, part, **mc_kw)

    pdf.output(str(pdf_path))
    return str(pdf_path), str(md_path), base_name


# ---------------------------------------------------------------------------
# public API
# ---------------------------------------------------------------------------

def triave_progress(
    case_text: str,
    numero_processo: str = "((indicar número))",
    reclamante: str = "((Reclamante))",
    reclamado: str = "((Reclamado))",
    valor_processo: str = "((valor))",
    local_data: str = "((Local e data))",
    manual_sanador: str = "",
    manual_motivacao: str = "",
    ollama_model: str = "gemma3:1b",
) -> Iterator[tuple[str, str, str | None, str | None, str, str]]:
    """Yield ``(status, markdown_preview, pdf_path, md_path, workflow_html, estado_panel)``.

    ``pdf_path`` and ``md_path`` are ``None`` until the final yield (after export).
    ``workflow_html`` updates after each timed step (retrieval, each LLM call, export).
    ``estado_panel`` is plain text for the Gradio *Estado* box (loading line + streamed thought).
    """
    idle_html = TRIAVE_WORKFLOW_IDLE_HTML
    if not (case_text or "").strip():
        yield (
            "Introduza o texto do caso antes de gerar.",
            "_Aguardando texto do caso._",
            None,
            None,
            idle_html,
            "[Aguarde]\nIntroduza o texto do caso antes de gerar.\n" + ("=" * 44),
        )
        return

    _ensure_langchain_and_fpdf()

    from langchain_community.chat_models import ChatOllama  # type: ignore[import]
    from langchain_core.prompts import ChatPromptTemplate  # type: ignore[import]

    from src.retrieval.law_retrieval import LawRetriever, hits_to_context

    conteudo = _normalize_ws(case_text)
    completed: list[tuple[str, float]] = []

    retriever = LawRetriever()
    query_text = conteudo[:2000]
    t_ret0 = time.perf_counter()
    try:
        hits = retriever.retrieve_hybrid(query_text, n_results=20)
        retrieval_mode = "hybrid"
    except Exception as exc:
        hits = retriever.retrieve(query_text, n_results=20)
        retrieval_mode = f"dense (hybrid failed: {exc})"

    retrieval_context = hits_to_context(hits, strip_passage_prefix=True)
    if len(retrieval_context) > 18000:
        retrieval_context = retrieval_context[:18000] + "\n..."
    t_ret = time.perf_counter() - t_ret0
    completed.append((f"Recuperação local ({len(hits)} excertos)", t_ret))

    ollama_base = (os.environ.get("OLLAMA_BASE_URL") or "http://127.0.0.1:11434").rstrip("/")
    llm = ChatOllama(
        model=ollama_model,
        temperature=0.2,
        base_url=ollama_base,
        streaming=True,
    )

    def make_runnable(criterion: str, human_tpl: str) -> Any:
        prompt = ChatPromptTemplate.from_messages([
            ("system", _INSTRUCTION + "\n" + criterion),
            ("human", human_tpl + _HUMAN_COT_REMINDER),
        ])
        return prompt | llm

    runnable_relatorio = make_runnable(_C_RELATORIO, "{conteudo}")
    runnable_letigio = make_runnable(_C_LETIGIO, "{conteudo}")
    runnable_fundamentacao = make_runnable(
        _C_FUNDAMENTACAO,
        "{conteudo}\n\n# Informação fornecida:\n{result_txt}",
    )
    runnable_fundamentacao_direito = make_runnable(
        _C_FUNDAMENTACAO_DIREITO,
        "{conteudo}\n{fundamentacao}\n\n# Informação fornecida:\n{result_txt}",
    )
    runnable_decisao = make_runnable(
        _C_DECISAO,
        "{fundamentacao}\n{fundamentacao_direito}",
    )
    runnable_summario = make_runnable(
        _C_SUMMARIO,
        "{fundamentacao}\n{fundamentacao_direito}\n{decisao}",
    )

    chains_in_order: list[tuple[Any, str, str]] = [
        (runnable_relatorio, "relatorio", "I. Relatório"),
        (runnable_letigio, "letigio", "III. Objeto do litígio"),
        (runnable_fundamentacao, "fundamentacao", "IV. Fundamentação (facto)"),
        (runnable_fundamentacao_direito, "fundamentacao_direito", "VI. Fundamentação de direito"),
        (runnable_decisao, "decisao", "VII. Decisão"),
        (runnable_summario, "summario", "Sumário"),
    ]

    preview_sections: list[tuple[str, str]] = [
        (
            "### Recuperação local",
            f"{len(hits)} excertos ({retrieval_mode}). "
            f"Tamanho do contexto agregado: {len(retrieval_context)} caracteres.",
        ),
    ]
    yield (
        f"Recuperação: {len(hits)} excertos ({retrieval_mode}).",
        _join_preview_sections(preview_sections),
        None,
        None,
        _render_workflow_html(completed, None, show_total=False),
        _format_triave_estado_retrieval(
            len(hits), retrieval_mode, len(retrieval_context), len(conteudo)
        ),
    )

    state: dict[str, Any] = {"conteudo": conteudo, "result_txt": retrieval_context}
    for runnable, out_key, label in chains_in_order:
        yield (
            f"A gerar: {label}…",
            _join_preview_sections(preview_sections),
            None,
            None,
            _render_workflow_html(completed, f"LLM: {label}", show_total=False),
            _format_triave_estado_loading(f"A gerar: {label}…", ""),
        )
        t_llm0 = time.perf_counter()
        heading = _STEP_HEADING_BY_KEY.get(out_key, f"### {label}")
        preview_sections.append((heading, ""))

        acc = ""
        chars_since_emit = 0
        last_emit = time.perf_counter()
        for chunk in runnable.stream(state):
            delta = _stream_chunk_content(chunk)
            if not delta:
                continue
            prev_len = len(acc)
            acc = _merge_stream_piece(acc, delta)
            grown = len(acc) - prev_len
            if grown <= 0:
                continue
            chars_since_emit += grown
            now = time.perf_counter()
            interval_ok = (now - last_emit) >= _TRIAVE_PREVIEW_MIN_INTERVAL
            char_ok = chars_since_emit >= _TRIAVE_PREVIEW_MIN_CHARS
            if char_ok or interval_ok:
                preview_sections[-1] = (heading, acc)
                yield (
                    f"A gerar: {label}… ({len(acc)} caracteres)",
                    _join_preview_sections(preview_sections),
                    None,
                    None,
                    _render_workflow_html(completed, f"LLM: {label}", show_total=False),
                    _format_triave_estado_loading(
                        f"A gerar: {label}… ({len(acc)} caracteres)", acc
                    ),
                )
                chars_since_emit = 0
                last_emit = now

        if chars_since_emit > 0 and acc.strip():
            preview_sections[-1] = (heading, acc)
            yield (
                f"A gerar: {label}… ({len(acc)} caracteres)",
                _join_preview_sections(preview_sections),
                None,
                None,
                _render_workflow_html(completed, f"LLM: {label}", show_total=False),
                _format_triave_estado_loading(
                    f"A gerar: {label}… ({len(acc)} caracteres)", acc
                ),
            )

        reasoning, fill = _split_cot_and_fill(acc)
        state["_cot_" + out_key] = reasoning
        state[out_key] = fill
        t_llm = time.perf_counter() - t_llm0
        completed.append((f"LLM: {label}", t_llm))

        preview_sections[-1] = (heading, _preview_step_markdown(reasoning, fill))
        yield (
            f"Concluído: {label}.",
            _join_preview_sections(preview_sections),
            None,
            None,
            _render_workflow_html(completed, None, show_total=False),
            _format_triave_estado_step_done(label, reasoning, fill),
        )

    sanador_block = manual_sanador.strip() or _DEFAULT_MANUAL_SANADOR
    motivacao_block = manual_motivacao.strip() or _DEFAULT_MANUAL_MOTIVACAO

    final_markdown = _assemble_final_markdown(
        numero_processo=numero_processo,
        reclamante=reclamante,
        reclamado=reclamado,
        valor_processo=valor_processo,
        local_data=local_data,
        sanador_block=sanador_block,
        motivacao_block=motivacao_block,
        ans_sumario=_coerce_llm_text(state["summario"]),
        ans_relatorio=_coerce_llm_text(state["relatorio"]),
        ans_letigio=_coerce_llm_text(state["letigio"]),
        ans_fundamentacao=_coerce_llm_text(state["fundamentacao"]),
        ans_fundamentacao_direito=_coerce_llm_text(state["fundamentacao_direito"]),
        ans_decisao=_coerce_llm_text(state["decisao"]),
        retrieval_context=retrieval_context,
    )

    yield (
        "A exportar Markdown e PDF…",
        final_markdown,
        None,
        None,
        _render_workflow_html(completed, "Exportação (Markdown + PDF)", show_total=False),
        "[A carregar] Exportação\n"
        + ("=" * 44)
        + "\nA gerar ficheiros Markdown e PDF a partir do rascunho completo…",
    )

    t_ex0 = time.perf_counter()
    pdf_path, md_path, base_name = _write_markdown_and_pdf(final_markdown)
    t_ex = time.perf_counter() - t_ex0
    completed.append(("Exportação (Markdown + PDF)", t_ex))

    out_dir = ROOT / "outputs" / "decisions"
    chain_step_keys = [k for _, k, _ in chains_in_order]
    prov_path = _write_triave_provenance(
        out_dir,
        base_name,
        ollama_base=ollama_base,
        ollama_model=ollama_model,
        retrieval_mode=retrieval_mode,
        retriever=retriever,
        n_hits=len(hits),
        chain_steps=chain_step_keys,
    )

    status = (
        f"Concluído — {len(hits)} excertos recuperados ({retrieval_mode}), "
        f"modelo: {ollama_model}\n"
        f"PDF: {pdf_path}\n"
        f"MD:  {md_path}\n"
        f"Provenance: {prov_path}"
    )
    yield (
        status,
        final_markdown,
        pdf_path,
        md_path,
        _render_workflow_html(completed, None, show_total=True),
        status + "\n\n" + ("=" * 44) + "\nGeração concluída. Pode descarregar o PDF e o Markdown acima.",
    )


def run_triave(
    case_text: str,
    numero_processo: str = "((indicar número))",
    reclamante: str = "((Reclamante))",
    reclamado: str = "((Reclamado))",
    valor_processo: str = "((valor))",
    local_data: str = "((Local e data))",
    manual_sanador: str = "",
    manual_motivacao: str = "",
    ollama_model: str = "gemma3:1b",
) -> tuple[str, str, str]:
    """Run the full TRIAVE chain and export PDF + Markdown.

    Returns (pdf_path, md_path, status_message).
    Raises on hard errors so the caller can surface them to the UI.
    """
    pdf_path = ""
    md_path = ""
    status = ""
    for status, _preview, pdf_p, md_p, _workflow_html, _estado in triave_progress(
        case_text,
        numero_processo=numero_processo,
        reclamante=reclamante,
        reclamado=reclamado,
        valor_processo=valor_processo,
        local_data=local_data,
        manual_sanador=manual_sanador,
        manual_motivacao=manual_motivacao,
        ollama_model=ollama_model,
    ):
        if pdf_p and md_p:
            pdf_path, md_path = pdf_p, md_p
    return pdf_path, md_path, status
