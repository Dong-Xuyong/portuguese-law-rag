"""Smoke checks for layout and imports (no GPU / Chroma required for path tests)."""

from __future__ import annotations

from pathlib import Path

from config.settings import settings


def test_settings_paths_exist() -> None:
    assert settings.project_root.is_dir()
    assert (settings.project_root / "src" / "retrieval" / "law_retrieval.py").is_file()
    assert settings.raw_laws_dir.is_dir()


def test_default_chroma_dir_matches_law_retriever_default() -> None:
    from src.retrieval.law_retrieval import _default_chroma_dir

    assert _default_chroma_dir() == settings.chroma_db_dir
