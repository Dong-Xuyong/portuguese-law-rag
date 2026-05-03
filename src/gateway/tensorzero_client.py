"""HTTP client for TensorZero inference gateway — implement when the sidecar is up."""

from __future__ import annotations

from pathlib import Path


def load_config_path() -> Path:
    return Path(__file__).resolve().parent / "config" / "tensorzero.yaml"
