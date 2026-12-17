"""Application settings loaded from configs/app.yaml and environment variables."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

from nids.config import PROJECT_ROOT, load_yaml_config, resolve_project_path


class AppSettings(BaseSettings):
    """Runtime settings for the FastAPI NIDS backend."""

    model_config = SettingsConfigDict(env_prefix="NIDS_", extra="ignore")

    app_name: str = "AI-Powered NIDS API"
    app_version: str = "0.1.0"
    api_prefix: str = "/api/v1"
    cors_origins: list[str] = ["http://localhost:5173", "http://localhost:3000"]
    max_upload_mb: int = 25
    max_batch_rows: int = 50_000
    database_url: str = "sqlite:///./data/nids_history.db"
    artifacts_dir: str = "artifacts"
    mlruns_dir: str = "mlruns"
    preload_model_ids: list[str] = [
        "nsl_kdd_multiclass_improved_knn_ig_weighted",
        "nsl_kdd_binary_improved_knn_ig_weighted",
        "cicids2017_multiclass_improved_knn_ig_weighted",
        "cicids2017_multiclass_random_forest",
    ]

    @property
    def artifacts_path(self) -> Path:
        return resolve_project_path(self.artifacts_dir)

    @property
    def mlruns_path(self) -> Path:
        return resolve_project_path(self.mlruns_dir)

    @property
    def registry_path(self) -> Path:
        return self.artifacts_path / "models" / "registry.json"


@lru_cache(maxsize=1)
def get_settings() -> AppSettings:
    """Load YAML defaults merged with NIDS_* environment overrides."""
    yaml_path = PROJECT_ROOT / "configs" / "app.yaml"
    defaults: dict = {}
    if yaml_path.exists():
        raw = load_yaml_config(yaml_path).get("app", {})
        defaults = {
            "app_name": raw.get("name", "AI-Powered NIDS API"),
            "app_version": raw.get("version", "0.1.0"),
            "api_prefix": raw.get("api_prefix", "/api/v1"),
            "cors_origins": raw.get("cors_origins", ["http://localhost:5173", "http://localhost:3000"]),
            "max_upload_mb": raw.get("max_upload_mb", 25),
            "max_batch_rows": raw.get("max_batch_rows", 50_000),
            "database_url": raw.get("database_url", "sqlite:///./data/nids_history.db"),
            "artifacts_dir": raw.get("artifacts_dir", "artifacts"),
            "mlruns_dir": raw.get("mlruns_dir", "mlruns"),
        }
    return AppSettings(**defaults)
