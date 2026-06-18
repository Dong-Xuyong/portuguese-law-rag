"""Law chat CoT parsing (``### Raciocínio`` / ``### Resposta``)."""

from __future__ import annotations

from src.ui import chat_gradio as cg


def test_try_split_law_cot_content_with_both_headings() -> None:
    raw = "### Raciocínio\n\nPasso 1.\n\n### Resposta\n\nResposta final.\n"
    split, rac, ans = cg._try_split_law_cot_content(raw)
    assert split is True
    assert rac == "Passo 1."
    assert ans == "Resposta final."


def test_try_split_law_cot_content_resposta_only() -> None:
    raw = "Intro curta\n\n### Resposta\n\nSó isto."
    split, rac, ans = cg._try_split_law_cot_content(raw)
    assert split is True
    assert rac == "Intro curta"
    assert ans == "Só isto."


def test_try_split_law_cot_content_no_marker() -> None:
    raw = "Resposta sem cabeçalhos especiais."
    split, rac, ans = cg._try_split_law_cot_content(raw)
    assert split is False
    assert rac == ""
    assert ans == "Resposta sem cabeçalhos especiais."


def test_law_chat_user_block_escapes_fences() -> None:
    inner = cg._law_chat_user_block("a ``` b")
    assert "a ''' b" in inner
    assert "a ``` b" not in inner


def test_law_chat_wrap_prefixes_body() -> None:
    w = cg._law_chat_wrap("Olá?", "## X\n\nY")
    assert "## A sua pergunta" in w
    assert "Olá?" in w
    assert "## X" in w
