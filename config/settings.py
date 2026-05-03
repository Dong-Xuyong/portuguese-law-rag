"""Central configuration; extend with API keys as you integrate providers."""

from __future__ import annotations

from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

_PROJECT_ROOT = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=_PROJECT_ROOT / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    @property
    def project_root(self) -> Path:
        return _PROJECT_ROOT

    @property
    def chroma_db_dir(self) -> Path:
        return self.project_root / "data" / "indexes" / "chroma_db"

    @property
    def e5_index_dir(self) -> Path:
        return self.project_root / "data" / "indexes" / "e5_index"

    @property
    def raw_laws_dir(self) -> Path:
        return self.project_root / "data" / "raw" / "laws"


settings = Settings()
