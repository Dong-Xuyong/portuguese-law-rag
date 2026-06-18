"""TRIAVE streaming preview: no real Ollama or Chroma (mocked LLM + retriever)."""

from __future__ import annotations

from pathlib import Path

import pytest
from langchain_core.language_models.fake_chat_models import FakeListChatModel
from langchain_core.messages import AIMessageChunk

from src.ui import triave_chain as tc


def test_merge_stream_piece_delta_and_cumulative() -> None:
    assert tc._merge_stream_piece("", "hello") == "hello"
    assert tc._merge_stream_piece("hel", "hello") == "hello"
    assert tc._merge_stream_piece("hel", "lo") == "hello"
    assert tc._merge_stream_piece("x", "") == "x"


def test_stream_chunk_content() -> None:
    assert tc._stream_chunk_content(AIMessageChunk(content="ab")) == "ab"
    assert tc._stream_chunk_content(AIMessageChunk(content="")) == ""


def test_split_cot_and_fill_markers() -> None:
    raw = "### Raciocínio\n\nFactos relevantes.\n\n### Preenchimento\n\nCorpo jurídico.\n"
    rac, pre = tc._split_cot_and_fill(raw)
    assert rac == "Factos relevantes."
    assert pre == "Corpo jurídico."


def test_split_cot_and_fill_alternate_heading_levels() -> None:
    raw = "## Raciocínio\n\nx\n\n## Preenchimento\n\ny\n"
    rac, pre = tc._split_cot_and_fill(raw)
    assert rac == "x"
    assert pre == "y"


def test_split_cot_and_fill_fallback_no_preenchimento_header() -> None:
    rac, pre = tc._split_cot_and_fill("  Texto sem marcadores CoT  ")
    assert rac == ""
    assert pre == "Texto sem marcadores CoT"


def test_split_cot_orphan_raciocinio_then_legalish() -> None:
    raw = "### Raciocínio\n\nMeta curta.\n\n**4.1 Factos Provados**\nCorpo."
    rac, pre = tc._split_cot_and_fill(raw)
    assert rac == ""
    assert "**4.1 Factos Provados**" in pre
    assert "Meta curta." not in pre


def test_split_cot_orphan_raciocinio_only_meta() -> None:
    raw = "### Raciocínio\n\nSó meta sem secção legal."
    rac, pre = tc._split_cot_and_fill(raw)
    assert rac == ""
    assert "Só meta" in pre


def test_preview_step_markdown_includes_details_when_cot() -> None:
    md = tc._preview_step_markdown("linha", "corpo")
    assert "Raciocínio (passo)" in md
    assert "<pre>" in md
    assert "linha" in md
    assert "corpo" in md


def test_triave_progress_emits_preview_streaming_yields(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(tc, "_TRIAVE_PREVIEW_MIN_CHARS", 1)
    monkeypatch.setattr(tc, "_TRIAVE_PREVIEW_MIN_INTERVAL", 0.0)

    class _FakeRetriever:
        def __init__(self, *a: object, **k: object) -> None:
            pass

        def retrieve_hybrid(self, *a: object, **k: object) -> list[dict]:
            return [{"text": "passage: artigo de teste", "metadata": {"topic": "t"}}]

        def retrieve(self, *a: object, **k: object) -> list[dict]:
            return self.retrieve_hybrid()

    def _fake_ollama(**kwargs: object) -> FakeListChatModel:
        return FakeListChatModel(
            responses=["AB", "CD", "EF", "GH", "IJ", "KL", "MN"],
            sleep=None,
        )

    monkeypatch.setattr("src.retrieval.law_retrieval.LawRetriever", _FakeRetriever)
    monkeypatch.setattr("langchain_community.chat_models.ChatOllama", _fake_ollama)

    def _fake_write_md_pdf(markdown: str) -> tuple[str, str, str]:
        md_path = tmp_path / "out.md"
        pdf_path = tmp_path / "out.pdf"
        md_path.write_text(markdown, encoding="utf-8")
        pdf_path.write_bytes(b"pdf")
        return str(pdf_path), str(md_path), "testcase"

    monkeypatch.setattr(tc, "_write_markdown_and_pdf", _fake_write_md_pdf)

    def _fake_prov(*_a: object, **_k: object) -> str:
        p = tmp_path / "prov.json"
        p.write_text("{}", encoding="utf-8")
        return str(p)

    monkeypatch.setattr(tc, "_write_triave_provenance", _fake_prov)

    rows = list(
        tc.triave_progress(
            "Caso de teste para streaming.",
            ollama_model="fake-model",
        )
    )
    assert rows, "expected at least one yield"
    assert len(rows[0]) == 6, "each yield must include estado_panel"

    mid = [r for r in rows if "caracteres" in r[0]]
    assert len(mid) >= 2, "expected multiple streaming status yields with min_chars=1"
    assert any("[A carregar]" in r[5] for r in mid)

    last = rows[-1]
    status, preview, pdf_p, md_p, _wf, estado = last
    assert "Concluído" in status
    assert pdf_p and md_p
    assert Path(pdf_p).is_file()
    assert "## I. Relatório" in preview
    assert "AB" in preview
    assert "Geração concluída" in estado or "Concluído" in estado
