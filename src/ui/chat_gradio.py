"""
Gradio app with a collapsible left **Sidebar** (Gradio ``Sidebar``) and vertical navigation:

1. **Assistente de Direito** — chat over ``LawRetriever`` (Serafim + Chroma by default,
   optional BM25 hybrid); resposta Ollama em **streaming** (palavra a palavra quando o troço
   da API for longo); **Pensamento** em ``<details>`` quando o modelo expuser raciocínio.
2. **TRIAVE** — caso, metadados, modelo e botão **Gerar Rascunho**.
3. **Rascunho de Decisão** — pré-visualização sequencial, tempos, estado e descargas
   (PDF / Markdown). Ao gerar com texto válido, a vista muda automaticamente para aqui.

Run from repo root::

    python -m src.ui.chat_gradio

Environment:

- ``OLLAMA_BASE_URL`` — optional; overrides the default ``http://127.0.0.1:11434`` used to reach Ollama.
- ``OLLAMA_CHAT_MODEL`` — default Ollama model for chat and TRIAVE (defaults to ``gemma3:1b``).
- ``CHAT_UI_PORT`` — Gradio port (default ``7860``).
- ``LAW_CHAT_STREAM_PAUSE_SEC`` — optional delay between streamed words in the law chat (default ``0.012``; set ``0`` to disable).
- ``TRIAVE_ESTADO_MAX_CHARS`` — maximum characters shown in the TRIAVE *Estado* thought panel per tick (default ``12000``).
- ``TRIAVE_PREVIEW_STREAM_MIN_CHARS`` / ``TRIAVE_PREVIEW_STREAM_MIN_INTERVAL_SEC`` — throttle for live Markdown preview during each TRIAVE LLM step (defaults ``160`` / ``0.04``; lower chars or ``0`` interval for more frequent UI updates).
"""
from __future__ import annotations

import html
import json
import os
import re
import time
from collections.abc import Iterator
from typing import Any

import httpx

from src.retrieval.law_retrieval import LawRetriever, hits_to_context
from src.ui.triave_chain import TRIAVE_WORKFLOW_IDLE_HTML, _fmt_duration

OLLAMA_CHAT_CHOICES: tuple[str, ...] = (
    "llama3.1:8b",
    "bge-m3:latest",
    "qwen3.5:latest",
    "gemma3:1b",
)
_DEFAULT_CHAT_MODEL = "gemma3:1b"
# Used when ``OLLAMA_BASE_URL`` is unset (typical local Ollama install).
_DEFAULT_OLLAMA_BASE = "http://127.0.0.1:11434"
_FILTER_ANY = "(qualquer)"

# Pause between streamed word chunks in the law assistant (0 = no delay).
_LAW_CHAT_STREAM_PAUSE_SEC = float(os.environ.get("LAW_CHAT_STREAM_PAUSE_SEC", "0.012"))

_retriever: LawRetriever | None = None


def _initial_ollama_dropdown_value() -> str:
    env = (os.environ.get("OLLAMA_CHAT_MODEL") or "").strip()
    return env or _DEFAULT_CHAT_MODEL


def _get_retriever() -> LawRetriever:
    global _retriever
    if _retriever is None:
        _retriever = LawRetriever()
    return _retriever


def _norm_filter(s: str) -> str | None:
    s = (s or "").strip()
    if not s or s == _FILTER_ANY:
        return None
    return s


def _meta_table_pt(meta: dict[str, Any]) -> str:
    rows: list[str] = []
    for label, key in (
        ("Tópico", "topic"),
        ("Ano", "year"),
        ("Site", "website"),
        ("Ficheiro", "filename"),
        ("Pasta", "folder"),
    ):
        v = str(meta.get(key) or "").strip()
        if not v:
            continue
        safe = v.replace("`", "'")
        rows.append(f"| {label} | `{safe}` |")
    if not rows:
        return "_Sem metadados._\n"
    return "| Metadado | Valor |\n|:---|:---|\n" + "\n".join(rows) + "\n"


def _hits_markdown_collapsible(hits: list[dict[str, Any]], preview_chars: int = 2400) -> str:
    """Markdown with one HTML ``<details>`` block per hit (metadata table + excerpt)."""
    parts: list[str] = ["## Passagens recuperadas\n"]
    for i, h in enumerate(hits, start=1):
        meta = h.get("metadata") or {}
        topic = str(meta.get("topic") or "").strip() or "—"
        year = str(meta.get("year") or "").strip() or "—"
        site = str(meta.get("website") or "").strip() or "—"
        sim = h.get("similarity")
        src = str(h.get("source") or "").strip()
        sim_s = ""
        if sim is not None:
            sim_s = f" · sim {sim:.4g}" if isinstance(sim, (float, int)) else f" · sim {sim}"
        src_s = f" · <em>{html.escape(src)}</em>" if src else ""
        summary = f"<strong>{i}.</strong> {html.escape(topic)} · {html.escape(year)} · {html.escape(site)}{sim_s}{src_s}"
        text = h.get("text") or ""
        if text.startswith("passage: "):
            text = text[len("passage: ") :]
        if len(text) > preview_chars:
            text = text[:preview_chars] + "…"
        excerpt = html.escape(text, quote=True)
        table = _meta_table_pt(meta)
        parts.append(
            f"<details>\n<summary>{summary}</summary>\n\n"
            f"{table}\n**Excerto**\n\n<pre>{excerpt}</pre>\n\n</details>\n\n"
        )
    return "".join(parts).rstrip() + "\n"


def _effective_ollama_base_url() -> str:
    """``OLLAMA_BASE_URL`` if set, else local Ollama default."""
    u = (os.environ.get("OLLAMA_BASE_URL") or "").strip().rstrip("/")
    if not u:
        u = _DEFAULT_OLLAMA_BASE.rstrip("/")
    if "://" not in u:
        u = "http://" + u.lstrip("/")
    return u.rstrip("/")


def _law_chat_user_block(question: str) -> str:
    """Markdown: show the user question at the top of the assistant bubble."""
    q = (question or "").strip().replace("```", "'''")
    if len(q) > 4000:
        q = q[:4000] + "\n…"
    return f"## A sua pergunta\n\n```\n{q}\n```\n\n"


def _law_chat_wrap(question: str, body: str) -> str:
    return _law_chat_user_block(question) + body


def _format_model_sections(thinking: str, content: str) -> str:
    """Markdown + HTML for optional model thinking and main reply."""
    parts: list[str] = []
    t = (thinking or "").strip()
    if t:
        esc = html.escape(thinking, quote=True)
        parts.append(
            "## Pensamento (modelo)\n\n"
            '<details open>\n<summary>Raciocínio interno</summary>\n\n'
            f"<pre>{esc}</pre>\n\n</details>\n\n"
        )
    parts.append("## Resposta (modelo)\n\n")
    parts.append(content or "")
    return "".join(parts)


_RE_LAW_RSP = re.compile(r"^\s*#{1,3}\s*Resposta\s*$", re.MULTILINE | re.IGNORECASE)
_RE_LAW_RAC = re.compile(r"^\s*#{1,3}\s*Racioc[ií]nio\s*$", re.MULTILINE | re.IGNORECASE)


def _try_split_law_cot_content(text: str) -> tuple[bool, str, str]:
    """If ``### Resposta`` is present, return ``(True, raciocínio, resposta)``; else ``(False, "", original)``."""
    if not (text or "").strip():
        return False, "", ""
    t = text.replace("\r\n", "\n").replace("\r", "\n").strip()
    m_rsp = _RE_LAW_RSP.search(t)
    if not m_rsp:
        return False, "", t
    answer = t[m_rsp.end() :].lstrip("\n").strip()
    head = t[: m_rsp.start()]
    m_rac = _RE_LAW_RAC.search(head)
    if m_rac is not None:
        rac = head[m_rac.end() :].strip()
    else:
        rac = head.strip()
    return True, rac, answer


def _iter_word_cumulative(before: str, addition: str) -> Iterator[str]:
    """Yields ``before +`` each successive word (``\\S+``) and trailing whitespace from ``addition``."""
    tokens = re.findall(r"\S+\s*", addition, flags=re.UNICODE)
    if not tokens:
        yield before
        return
    acc = before
    for tok in tokens:
        acc += tok
        yield acc


def _iter_ollama_chat_deltas(
    question: str,
    context: str,
    model_from_ui: str,
) -> Iterator[tuple[str, str]]:
    """Yields ``(thinking_delta, content_delta)`` for each streamed JSON line from Ollama ``/api/chat``."""
    base = _effective_ollama_base_url()
    model = (model_from_ui or "").strip() or (
        os.environ.get("OLLAMA_CHAT_MODEL", _DEFAULT_CHAT_MODEL).strip() or _DEFAULT_CHAT_MODEL
    )
    if model.lower().startswith("bge-m3"):
        yield (
            "",
            "_O modelo `bge-m3` serve para _embeddings_, não para conversação via "
            "`/api/chat`. Escolha outro modelo na lista para gerar uma resposta._",
        )
        return

    payload: dict[str, Any] = {
        "model": model,
        "messages": [
            {
                "role": "system",
                "content": (
                    "Respond in European Portuguese. Use only the provided context. "
                    "If the context does not answer the question, say briefly that you cannot infer it from the excerpts. "
                    "Unless the chat API exposes a separate native reasoning field, structure your reply with two "
                    "markdown headings on their own lines: first ``### Raciocínio`` (brief step-by-step reasoning from "
                    "the excerpts only), then ``### Resposta`` (the concise final answer). "
                    "Do not add other top-level headings before ``### Raciocínio``."
                ),
            },
            {
                "role": "user",
                "content": f"Context:\n{context}\n\nQuestion:\n{question}",
            },
        ],
        "stream": True,
    }
    try:
        with httpx.Client(timeout=300.0) as client:
            with client.stream("POST", f"{base}/api/chat", json=payload) as resp:
                resp.raise_for_status()
                any_chunk = False
                for raw in resp.iter_lines():
                    if raw is None:
                        continue
                    line_str = raw.decode("utf-8") if isinstance(raw, (bytes, bytearray)) else raw
                    line_str = (line_str or "").strip()
                    if not line_str:
                        continue
                    try:
                        data = json.loads(line_str)
                    except json.JSONDecodeError:
                        continue
                    msg = data.get("message") or {}
                    d_think = msg.get("thinking") or msg.get("thought") or ""
                    if d_think is None:
                        d_think = ""
                    elif not isinstance(d_think, str):
                        d_think = str(d_think)
                    d_content = msg.get("content") or ""
                    if d_content is None:
                        d_content = ""
                    elif not isinstance(d_content, str):
                        d_content = str(d_content)
                    if d_think or d_content:
                        any_chunk = True
                        yield d_think, d_content
                    if data.get("done"):
                        break
                if not any_chunk:
                    yield (
                        "",
                        "_O stream Ollama terminou sem conteúdo. Confirme `ollama serve` e o nome do modelo._",
                    )
    except Exception as e:
        yield "", f"_(Erro Ollama: `{e}`)_"


def _iter_assistant_markdown_stream(
    question: str,
    context: str,
    model_from_ui: str,
) -> Iterator[str]:
    """Full assistant markdown per visible step: thinking stream + answer (API + word-smoothed)."""
    think_acc = ""
    content_acc = ""
    last_md: str | None = None

    def _emit(md: str) -> Iterator[str]:
        nonlocal last_md
        if md != last_md:
            yield md
            last_md = md

    for d_think, d_content in _iter_ollama_chat_deltas(question, context, model_from_ui):
        if d_think:
            if think_acc and d_think.startswith(think_acc):
                think_acc = d_think
            else:
                think_acc += d_think
            yield from _emit(_format_model_sections(think_acc, content_acc))
        if d_content:
            if content_acc and d_content.startswith(content_acc):
                suffix = d_content[len(content_acc) :]
                for content_acc in _iter_word_cumulative(content_acc, suffix):
                    yield from _emit(_format_model_sections(think_acc, content_acc))
                    if _LAW_CHAT_STREAM_PAUSE_SEC > 0:
                        time.sleep(_LAW_CHAT_STREAM_PAUSE_SEC)
            else:
                for content_acc in _iter_word_cumulative(content_acc, d_content):
                    yield from _emit(_format_model_sections(think_acc, content_acc))
                    if _LAW_CHAT_STREAM_PAUSE_SEC > 0:
                        time.sleep(_LAW_CHAT_STREAM_PAUSE_SEC)

    if not (think_acc or "").strip():
        split, rac, ans = _try_split_law_cot_content(content_acc)
        if split:
            yield from _emit(_format_model_sections(rac, ans))


def _stream_ollama_live_then_passages(
    question: str,
    context: str,
    model_from_ui: str,
    passages_md: str,
    timing_retrieval: float,
    *,
    chat_prefix: str,
) -> Iterator[str]:
    """Ollama streaming (thinking + answer), then passages + timing on the last yield.

    ``chat_prefix`` is prepended to every chunk (e.g. user question + retrieval summary) so the
    Chatbot bubble is never empty while waiting for the first token.
    """
    yield chat_prefix + "_À espera da primeira resposta do modelo (Ollama)…_\n"
    t_oll0 = time.perf_counter()
    tail_block = f"\n\n{passages_md.rstrip()}"
    last: str | None = None
    for md in _iter_assistant_markdown_stream(question, context, model_from_ui):
        if md != last:
            yield chat_prefix + md
            last = md
    t_oll = time.perf_counter() - t_oll0
    timing_line = (
        f"\n\n---\n**Timing:** Retrieval: {_fmt_duration(timing_retrieval)}"
        f" · Ollama: {_fmt_duration(t_oll)}"
    )
    if last is not None:
        yield chat_prefix + last + tail_block + timing_line
    else:
        yield (
            chat_prefix
            + _format_model_sections("", "_Sem resposta do modelo._")
            + tail_block
            + timing_line
        )


def respond(
    message: str,
    _history: list,
    topic: str,
    year: str,
    website: str,
    n_results: int,
    ollama_model: str,
) -> Iterator[str]:
    message = (message or "").strip()
    if not message:
        yield "Ask a question about the indexed law passages."
        return

    yield _law_chat_wrap(
        message,
        "## Recuperação\n\n"
        "_A consultar o índice de leis (Chroma / BM25). Na primeira utilização o modelo de "
        "embeddings pode demorar._\n\n---\n\n",
    )

    t_ret0 = time.perf_counter()
    try:
        r = _get_retriever()
        hits = r.retrieve_hybrid(
            message,
            topic=_norm_filter(topic),
            year=_norm_filter(year),
            website=_norm_filter(website),
            n_results=int(n_results),
        )
    except Exception as e:
        t_ret = time.perf_counter() - t_ret0
        yield _law_chat_wrap(
            message,
            "## Erro na recuperação\n\n"
            f"Não foi possível consultar o índice: `{e}`\n\n"
            "Confirme que `data/indexes/chroma_db` existe e foi construído conforme o README.\n\n"
            f"---\n**Timing:** Recuperação: {_fmt_duration(t_ret)}",
        )
        return

    t_ret = time.perf_counter() - t_ret0

    if not hits:
        yield _law_chat_wrap(
            message,
            "## Recuperação\n\n"
            "_Não foram encontradas passagens com os filtros actuais._ "
            "Experimente limpar tópico / ano / site ou reconstruir o índice.\n\n"
            f"---\n**Timing:** Recuperação: {_fmt_duration(t_ret)}",
        )
        return

    passages_md = _hits_markdown_collapsible(hits)
    ctx = hits_to_context(hits, strip_passage_prefix=True)
    if len(ctx) > 12000:
        ctx = ctx[:12000] + "\n…"

    chat_prefix = (
        _law_chat_user_block(message)
        + f"## Recuperação\n\n**{len(hits)}** excerto(s) em {_fmt_duration(t_ret)}.\n\n---\n\n"
    )

    yield from _stream_ollama_live_then_passages(
        message, ctx, ollama_model, passages_md, t_ret, chat_prefix=chat_prefix
    )


# DeepSeek-inspired dark shell (Gradio theme + targeted CSS). Tweak without changing retrieval logic.
_DEEPSEEK_LIKE_CSS = """
/* Force a single dark palette (matches light/dark theme tokens below). */
.gradio-container {
  --ds-bg: #0d0d0d;
  --ds-panel: #141414;
  --ds-line: #262626;
  --ds-user: #153548;
  --ds-bot: #1a1a1a;
  --ds-text: #e8e8e8;
  --ds-muted: #9ca3af;
  font-family: "Segoe UI Variable", "Segoe UI", system-ui, sans-serif !important;
}
.gradio-container,
.gradio-container .wrap,
.gradio-container .contain {
  background-color: var(--ds-bg) !important;
  color: var(--ds-text) !important;
}
.gradio-container h1,
.gradio-container h2,
.gradio-container h3,
.gradio-container label,
.gradio-container .label-wrap label {
  color: var(--ds-text) !important;
  font-weight: 600 !important;
  letter-spacing: 0.01em;
}
.gradio-container .markdown,
.gradio-container .prose,
.gradio-container .prose p {
  color: var(--ds-text) !important;
}
.gradio-container .block {
  border-color: var(--ds-line) !important;
  background: transparent !important;
}
.gradio-container textarea,
.gradio-container input[type="text"],
.gradio-container input[type="number"] {
  background: var(--ds-panel) !important;
  border: 1px solid var(--ds-line) !important;
  border-radius: 12px !important;
  color: var(--ds-text) !important;
}
.gradio-container .slider input {
  background: transparent !important;
}
/* Primary actions: cyan accent (DeepSeek-adjacent) */
.gradio-container button.primary,
.gradio-container .primary {
  background: #0891b2 !important;
  border: 1px solid #0e7490 !important;
  color: #f8fafc !important;
  border-radius: 10px !important;
}
.gradio-container button.primary:hover {
  background: #06b6d4 !important;
}
/* Chat transcript area */
.gradio-container [data-testid="chatbot"] {
  background: var(--ds-bg) !important;
  border: 1px solid var(--ds-line) !important;
  border-radius: 16px !important;
}
/* Message rows: soften default chrome */
.gradio-container .message-wrap,
.gradio-container .message {
  border-radius: 14px !important;
}
.gradio-container .user-row .message,
.gradio-container .user.message,
.gradio-container [data-testid="user"] {
  background: var(--ds-user) !important;
  border: 1px solid #1e4658 !important;
  color: var(--ds-text) !important;
}
.gradio-container .bot-row .message,
.gradio-container .bot.message,
.gradio-container [data-testid="bot"] {
  background: var(--ds-bot) !important;
  border: 1px solid var(--ds-line) !important;
  color: var(--ds-text) !important;
}
.gradio-container .bot.message details,
.gradio-container [data-testid="bot"] details {
  border: 1px solid var(--ds-line);
  border-radius: 10px;
  padding: 0.35rem 0.55rem 0.5rem;
  margin: 0.45rem 0;
  background: rgba(0, 0, 0, 0.22);
}
.gradio-container .bot.message summary,
.gradio-container [data-testid="bot"] summary {
  cursor: pointer;
  color: var(--ds-text);
  font-weight: 600;
  list-style-position: outside;
}
.gradio-container .bot.message details pre,
.gradio-container [data-testid="bot"] details pre {
  white-space: pre-wrap;
  word-break: break-word;
  font-size: 0.8125rem;
  line-height: 1.45;
  margin: 0.5rem 0 0;
  padding: 0.5rem 0.65rem;
  border-radius: 8px;
  background: #0a0a0a;
  border: 1px solid var(--ds-line);
  color: var(--ds-muted);
}
.gradio-container footer {
  display: none !important;
}
.gradio-container .secondary-text,
.gradio-container .caption {
  color: var(--ds-muted) !important;
}
/* TRIAVE sequential markdown preview */
#triave_sequential_md {
  max-height: min(70vh, 720px);
  overflow-y: auto;
  border: 1px solid var(--ds-line);
  border-radius: 12px;
  padding: 0.75rem 1rem;
  background: var(--ds-panel);
}
#triave_sequential_md .prose {
  max-width: none;
}
/* TRIAVE workflow timing panel */
.gradio-container .triave-workflow {
  border: 1px solid var(--ds-line);
  border-radius: 12px;
  padding: 0.65rem 0.85rem;
  background: var(--ds-panel);
  margin-top: 0.5rem;
  font-size: 0.8125rem;
}
.gradio-container .triave-workflow-title {
  font-weight: 600;
  color: var(--ds-text);
  margin-bottom: 0.35rem;
  letter-spacing: 0.02em;
}
.gradio-container .triave-workflow-row {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 0.75rem;
  padding: 0.28rem 0;
  border-bottom: 1px solid var(--ds-line);
  color: var(--ds-text);
}
.gradio-container .triave-workflow-row:last-of-type {
  border-bottom: none;
}
.gradio-container .triave-workflow-label {
  flex: 1;
  min-width: 0;
  color: var(--ds-muted);
}
.gradio-container .triave-workflow-time {
  flex-shrink: 0;
  font-variant-numeric: tabular-nums;
  color: var(--ds-muted);
}
.gradio-container .triave-workflow-row-active .triave-workflow-label,
.gradio-container .triave-workflow-row-active .triave-workflow-time {
  color: #22d3ee;
}
.gradio-container .triave-workflow-row-total .triave-workflow-label,
.gradio-container .triave-workflow-row-total .triave-workflow-time {
  font-weight: 600;
  color: var(--ds-text);
}
.gradio-container .triave-workflow-empty p {
  color: var(--ds-muted);
  margin: 0;
  font-size: 0.8rem;
}
/* Law chat: full-viewport overlay for filter settings (no gr.Modal in Gradio 5). */
.gradio-container .law-settings-scrim {
  position: fixed !important;
  inset: 0 !important;
  z-index: 10050 !important;
  width: 100vw !important;
  max-width: none !important;
  min-height: 100vh !important;
  margin: 0 !important;
  padding: 0 !important;
  display: flex !important;
  align-items: center !important;
  justify-content: center !important;
  background: rgba(0, 0, 0, 0.55) !important;
  border: none !important;
}
.gradio-container .law-settings-scrim > .wrap {
  width: 100% !important;
  max-width: none !important;
  display: flex !important;
  align-items: center !important;
  justify-content: center !important;
  min-height: 100vh !important;
  padding: 1rem !important;
  background: transparent !important;
}
.gradio-container .law-settings-dialog {
  width: min(440px, 100%) !important;
  max-width: min(440px, 92vw) !important;
  max-height: min(90vh, 640px);
  overflow-y: auto !important;
  border-radius: 16px !important;
  border: 1px solid var(--ds-line) !important;
  background: var(--ds-panel) !important;
  padding: 1rem 1.15rem 1.1rem !important;
  box-shadow: 0 24px 60px rgba(0, 0, 0, 0.55) !important;
}
.gradio-container .law-settings-dialog > .wrap {
  gap: 0.65rem !important;
}
.gradio-container .law-settings-open-btn {
  flex-shrink: 0;
}
/* Sidebar footer: push settings control to bottom */
.gradio-container .app-nav-sidebar .sidebar-content {
  display: flex;
  flex-direction: column;
  min-height: calc(100vh - 2.5rem);
}
.gradio-container .law-settings-sidebar-footer {
  margin-top: auto;
  padding-top: 0.75rem;
  width: 100%;
}
.gradio-container .law-settings-sidebar-footer > .wrap {
  justify-content: flex-end;
  width: 100%;
}
/* Law chat settings: compact gear (label is UTF-8 gear for simple a11y) */
.gradio-container .law-settings-sidebar-icon-btn button {
  min-width: 44px !important;
  min-height: 44px !important;
  width: 44px !important;
  height: 44px !important;
  padding: 0 !important;
  border-radius: 10px !important;
  display: inline-flex !important;
  align-items: center !important;
  justify-content: center !important;
  font-size: 1.2rem !important;
  line-height: 1 !important;
}
/* Collapsible app sidebar + vertical nav */
.gradio-container .sidebar {
  background: var(--ds-panel) !important;
  border-color: var(--ds-line) !important;
}
.gradio-container .sidebar .sidebar-content {
  padding: 0.75rem 0.85rem 1rem;
}
.gradio-container .app-nav-radio .wrap,
.gradio-container .app-nav-radio fieldset {
  flex-direction: column !important;
  align-items: stretch !important;
  gap: 0.4rem !important;
}
.gradio-container .app-nav-radio label {
  border-radius: 10px;
  padding: 0.45rem 0.55rem !important;
  margin: 0 !important;
  border: 1px solid transparent;
}
.gradio-container .app-nav-radio label:has(input:checked) {
  border-color: #0e7490;
  background: rgba(8, 145, 178, 0.12);
}
.gradio-container .app-main-column {
  min-width: 0;
  min-height: calc(100vh - 1.25rem);
  display: flex;
  flex-direction: column;
}
/* Law assistant tab: tall transcript area ("communication mode") */
.gradio-container .law-chat-comm {
  flex: 1 1 auto;
  min-height: 0;
  display: flex;
  flex-direction: column;
}
.gradio-container .law-chat-comm > .wrap {
  flex: 1 1 auto;
  min-height: 0;
  display: flex;
  flex-direction: column;
  gap: 0.35rem;
}
.gradio-container .law-chat-comm [data-testid="chatbot"] {
  flex: 1 1 auto !important;
  min-height: calc(100vh - 240px) !important;
  max-height: none !important;
}
.gradio-container .law-chat-comm .bubble-wrap,
.gradio-container .law-chat-comm .placeholder-content {
  min-height: calc(100vh - 260px) !important;
}
"""


def _chat_theme():
    import gradio as gr

    # Same colors for light/dark vars so the app always reads as a dark chat UI.
    dark = dict(
        body_background_fill="#0d0d0d",
        body_background_fill_dark="#0d0d0d",
        body_text_color="#e8e8e8",
        body_text_color_dark="#e8e8e8",
        body_text_color_subdued="#9ca3af",
        body_text_color_subdued_dark="#9ca3af",
        block_background_fill="#141414",
        block_background_fill_dark="#141414",
        block_border_color="#262626",
        block_border_color_dark="#262626",
        block_border_width="1px",
        block_border_width_dark="1px",
        border_color_primary="#262626",
        border_color_primary_dark="#262626",
        input_background_fill="#1a1a1a",
        input_background_fill_dark="#1a1a1a",
        input_border_color="#333333",
        input_border_color_dark="#333333",
        button_primary_background_fill="#0891b2",
        button_primary_background_fill_dark="#0891b2",
        button_primary_border_color="#0e7490",
        button_primary_border_color_dark="#0e7490",
        link_text_color="#22d3ee",
        link_text_color_dark="#22d3ee",
        shadow_drop="none",
        shadow_drop_lg="none",
        shadow_spread="none",
        shadow_spread_dark="none",
    )
    return (
        gr.themes.Base(
            primary_hue="cyan",
            secondary_hue="slate",
            neutral_hue="zinc",
            radius_size="lg",
        ).set(**dark)
    )


def _triave_generate_stream(
    case_text: str,
    numero_processo: str,
    reclamante: str,
    reclamado: str,
    valor_processo: str,
    local_data: str,
    manual_sanador: str,
    manual_motivacao: str,
    ollama_model: str,
):
    import gradio as gr

    from src.ui.triave_chain import triave_progress

    if not (case_text or "").strip():
        yield (
            "_Introduza o texto do caso antes de gerar._",
            "[Aguarde]\nIntroduza o texto do caso antes de gerar.\n" + ("=" * 44),
            gr.update(visible=False),
            gr.update(visible=False),
            TRIAVE_WORKFLOW_IDLE_HTML,
        )
        return

    hide_files = (gr.update(visible=False), gr.update(visible=False))
    err_html = (
        '<div class="triave-workflow triave-workflow-empty">'
        '<div class="triave-workflow-title">Fluxo e tempos</div>'
        "<p>Erro durante a execução.</p></div>"
    )
    try:
        for status, preview, pdf_p, md_p, workflow_html, estado_panel in triave_progress(
            case_text=case_text,
            numero_processo=numero_processo or "((indicar número))",
            reclamante=reclamante or "((Reclamante))",
            reclamado=reclamado or "((Reclamado))",
            valor_processo=valor_processo or "((valor))",
            local_data=local_data or "((Local e data))",
            manual_sanador=manual_sanador or "",
            manual_motivacao=manual_motivacao or "",
            ollama_model=(ollama_model or "").strip() or _DEFAULT_CHAT_MODEL,
        ):
            if pdf_p and md_p:
                yield (
                    preview,
                    estado_panel,
                    gr.update(value=pdf_p, visible=True),
                    gr.update(value=md_p, visible=True),
                    workflow_html,
                )
            else:
                yield preview, estado_panel, *hide_files, workflow_html
    except Exception as exc:
        err_estado = (
            f"[Erro]\n{exc}\n" + ("=" * 44) + "\nConsulte o terminal para mais detalhes."
        )
        yield (
            f"_Erro: `{exc}`_",
            err_estado,
            *hide_files,
            err_html,
        )


def _on_nav_section(choice: str):
    import gradio as gr

    is_chat = choice == "Assistente de Direito"
    is_triave = choice == "TRIAVE"
    is_draft = choice == "Rascunho de Decisão"
    return (
        gr.update(visible=is_chat),
        gr.update(visible=is_triave),
        gr.update(visible=is_draft),
        gr.update(visible=False),
        gr.update(visible=is_chat),
    )


def _maybe_switch_to_draft_when_generating(case_text: str):
    import gradio as gr

    if not (case_text or "").strip():
        return gr.update(), gr.update(), gr.update()
    return (
        gr.update(value="Rascunho de Decisão"),
        gr.update(visible=False),
        gr.update(visible=True),
    )


def main() -> None:
    import gradio as gr

    theme  = _chat_theme()
    _model_default = _initial_ollama_dropdown_value()

    try:
        r0 = _get_retriever()
        topic_choices = [_FILTER_ANY] + r0.get_distinct_metadata("topic")
        year_choices = [_FILTER_ANY] + r0.get_distinct_metadata("year")
        website_choices = [_FILTER_ANY] + r0.get_distinct_metadata("website")
    except Exception:
        topic_choices = year_choices = website_choices = [_FILTER_ANY]

    with gr.Blocks(
        theme=theme,
        css=_DEEPSEEK_LIKE_CSS,
        title="Assistente de Direito Português",
        fill_width=True,
    ) as demo:
        with gr.Sidebar(open=True, width=268, elem_classes=["app-nav-sidebar"]):
            gr.Markdown("### Secções")
            nav = gr.Radio(
                choices=[
                    "Assistente de Direito",
                    "TRIAVE",
                    "Rascunho de Decisão",
                ],
                value="Assistente de Direito",
                label="Navegação",
                elem_classes=["app-nav-radio"],
                container=False,
            )
            with gr.Row(elem_classes=["law-settings-sidebar-footer"]):
                open_law_settings = gr.Button(
                    "⚙",
                    variant="secondary",
                    size="sm",
                    elem_classes=["law-settings-open-btn", "law-settings-sidebar-icon-btn"],
                    elem_id="law-chat-settings-trigger",
                    scale=0,
                    min_width=44,
                )

        with gr.Column(scale=1, elem_classes=["app-main-column"]):
            with gr.Column(visible=True, elem_classes=["law-chat-comm"]) as chat_col:
                with gr.Column(visible=False, elem_classes=["law-settings-scrim"]) as law_settings_layer:
                    with gr.Column(elem_classes=["law-settings-dialog"]):
                        gr.Markdown(
                            "**Filtros e modelo Ollama** — tópico, ano e site filtram metadados "
                            "(correspondência exata; **(qualquer)** = sem filtro); **Chunks** limita excertos. "
                            f"O servidor Ollama usa `{_DEFAULT_OLLAMA_BASE}` por omissão (`OLLAMA_BASE_URL` "
                            "substitui se definido). Escolha o **modelo** abaixo."
                        )
                        law_topic = gr.Dropdown(
                            choices=topic_choices,
                            value=_FILTER_ANY,
                            label="Tópico",
                        )
                        law_year = gr.Dropdown(
                            choices=year_choices,
                            value=_FILTER_ANY,
                            label="Ano",
                        )
                        law_website = gr.Dropdown(
                            choices=website_choices,
                            value=_FILTER_ANY,
                            label="Site (website)",
                        )
                        law_chunks = gr.Slider(
                            minimum=5,
                            maximum=30,
                            value=10,
                            step=1,
                            label="Chunks",
                        )
                        law_ollama = gr.Dropdown(
                            choices=list(OLLAMA_CHAT_CHOICES),
                            value=_model_default,
                            label="Modelo chat (Ollama)",
                            allow_custom_value=True,
                        )
                        law_settings_done = gr.Button("Concluído", variant="primary")

                open_law_settings.click(
                    lambda: gr.update(visible=True),
                    inputs=None,
                    outputs=law_settings_layer,
                )
                law_settings_done.click(
                    lambda: gr.update(visible=False),
                    inputs=None,
                    outputs=law_settings_layer,
                )

                law_chatbot = gr.Chatbot(
                    type="tuples",
                    label="",
                    show_label=False,
                    height="calc(100vh - 200px)",
                    autoscroll=True,
                    elem_classes=["law-chatbot-transcript"],
                )
                gr.ChatInterface(
                    respond,
                    type="tuples",
                    chatbot=law_chatbot,
                    additional_inputs=[
                        law_topic,
                        law_year,
                        law_website,
                        law_chunks,
                        law_ollama,
                    ],
                    description=(
                        "Serafim + Chroma (híbrido se existir `bm25_sidecar.jsonl`). "
                        f"Ollama em `{_DEFAULT_OLLAMA_BASE}` por omissão (`OLLAMA_BASE_URL` para outro host). "
                        "Na barra lateral, prima o ícone de definições (⚙) para tópico, ano, site, chunks e modelo. "
                        f"Modelo por omissão `{_DEFAULT_CHAT_MODEL}` (`OLLAMA_CHAT_MODEL` no ambiente). "
                        "Resposta do modelo primeiro (streaming); passagens recolhíveis abaixo."
                    ),
                    fill_height=True,
                )

            with gr.Column(visible=False) as triave_inputs_col:
                gr.Markdown(
                    "### TRIAVE – Rascunho de Decisão Arbitral\n"
                    "Cole o texto completo do caso, preencha (opcionalmente) os metadados do "
                    "processo e prima **Gerar Rascunho**. O pipeline recupera 20 excertos "
                    "jurídicos locais, corre a cadeia LangChain **em etapas** (a pré-visualização "
                    "abre na secção **Rascunho de Decisão**) e exporta PDF + Markdown."
                )

                case_text_input = gr.Textbox(
                    label="Texto do Caso",
                    placeholder="Cole aqui o texto completo do caso…",
                    lines=18,
                )

                with gr.Accordion("Metadados do Processo", open=False):
                    num_proc = gr.Textbox(
                        label="Número do Processo", placeholder="((indicar número))"
                    )
                    reclam = gr.Textbox(label="Reclamante", placeholder="((Reclamante))")
                    reclamado = gr.Textbox(label="Reclamado", placeholder="((Reclamado))")
                    valor = gr.Textbox(label="Valor do Processo", placeholder="((valor))")
                    local_dt = gr.Textbox(label="Local e Data", placeholder="((Local e data))")

                with gr.Accordion("Secções manuais (editar antes de gerar)", open=False):
                    manual_san = gr.Textbox(
                        label="II. Sanador (manual)",
                        lines=6,
                        placeholder="Deixe em branco para usar o texto padrão.",
                    )
                    manual_mot = gr.Textbox(
                        label="V. Motivação (manual)",
                        lines=6,
                        placeholder="Deixe em branco para usar o texto padrão.",
                    )

                triave_model = gr.Dropdown(
                    choices=list(OLLAMA_CHAT_CHOICES),
                    value=_model_default,
                    label="Modelo Ollama",
                    allow_custom_value=True,
                )

                generate_btn = gr.Button("Gerar Rascunho", variant="primary")

            with gr.Column(visible=False) as triave_outputs_col:
                triave_sequential_md = gr.Markdown(
                    value="_Prima **Gerar Rascunho** na secção TRIAVE para ver o rascunho gerado sequencialmente._",
                    label="Rascunho (geração sequencial)",
                    elem_id="triave_sequential_md",
                )
                triave_workflow_html = gr.HTML(
                    value=TRIAVE_WORKFLOW_IDLE_HTML,
                    label="Fluxo e tempos",
                )

                status_box = gr.Textbox(
                    label="Estado",
                    interactive=False,
                    lines=12,
                    placeholder="Raciocínio e progresso do passo corrente aparecem aqui durante a geração.",
                )
                pdf_out = gr.File(label="Descarregar PDF", visible=False)
                md_out = gr.File(label="Descarregar Markdown", visible=False)

            nav.change(
                _on_nav_section,
                inputs=[nav],
                outputs=[
                    chat_col,
                    triave_inputs_col,
                    triave_outputs_col,
                    law_settings_layer,
                    open_law_settings,
                ],
            )

            generate_btn.click(
                fn=_maybe_switch_to_draft_when_generating,
                inputs=[case_text_input],
                outputs=[nav, triave_inputs_col, triave_outputs_col],
            ).then(
                fn=_triave_generate_stream,
                inputs=[
                    case_text_input,
                    num_proc,
                    reclam,
                    reclamado,
                    valor,
                    local_dt,
                    manual_san,
                    manual_mot,
                    triave_model,
                ],
                outputs=[
                    triave_sequential_md,
                    status_box,
                    pdf_out,
                    md_out,
                    triave_workflow_html,
                ],
            )

    port = int(os.environ.get("CHAT_UI_PORT", "7860"))
    demo.launch(server_name="127.0.0.1", server_port=port)


if __name__ == "__main__":
    main()
