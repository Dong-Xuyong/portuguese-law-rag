"""Shared file / CSV helpers for ingestion pipelines."""

from __future__ import annotations

from pathlib import Path


def read_text(path: Path, encoding: str = "utf-8") -> str:
    return path.read_text(encoding=encoding)
