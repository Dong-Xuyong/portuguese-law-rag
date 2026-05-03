"""
Future LightRAG integration: ``pip install lightrag-hku``, then fill in the class below.

Keep storage under ``data/indexes/lightrag_index/`` (see ``config/settings`` paths).
"""

from __future__ import annotations

from pathlib import Path


def lightrag_index_dir(project_root: Path | None = None) -> Path:
    """Resolved path for LightRAG working storage."""
    root = project_root or Path(__file__).resolve().parents[2]
    return root / "data" / "indexes" / "lightrag_index"


class LightRagLawRetriever:
    """
    Thin wrapper sketch — replace body after `from lightrag import LightRAG` (API per upstream docs).

    Typical steps:
      1. Point working_dir at ``lightrag_index_dir()``.
      2. Register your PT law text loader / graph mode as documented by LightRAG.
      3. Expose ``query(self, question: str) -> str`` (or return structured dicts + citations).
    """

    def __init__(self, working_dir: Path | None = None) -> None:
        self._working_dir = Path(working_dir) if working_dir else lightrag_index_dir()
        self._working_dir.mkdir(parents=True, exist_ok=True)

    def query(self, question: str) -> str:
        raise NotImplementedError("Install lightrag-hku and wire LightRAG.init + query here.")
