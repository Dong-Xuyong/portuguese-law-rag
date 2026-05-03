"""API module loads only when FastAPI is installed."""

from __future__ import annotations

import importlib.util


def test_fastapi_optional() -> None:
    spec = importlib.util.find_spec("fastapi")
    if spec is None:
        return
    from src.api.main import app

    assert app.title
