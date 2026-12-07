"""Runtime settings, read from the environment inside create_app (never at import time)."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from churn.config import git_sha


@dataclass(frozen=True)
class Settings:
    models_root: Path
    model_version: str | None
    log_level: str = "INFO"
    git_sha: str = "local"
    customers_csv: Path | None = None  # customer list for /ui; unset = list hidden

    @classmethod
    def from_env(cls) -> Settings:
        return cls(
            models_root=Path(os.environ.get("MODELS_ROOT", "models")),
            model_version=os.environ.get("MODEL_VERSION") or None,
            log_level=os.environ.get("LOG_LEVEL", "INFO"),
            git_sha=git_sha(),
            customers_csv=Path(os.environ["CUSTOMERS_CSV"])
            if os.environ.get("CUSTOMERS_CSV")
            else None,
        )
