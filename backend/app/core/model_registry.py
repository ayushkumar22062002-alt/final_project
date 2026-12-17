"""Allowlisted startup model registry (never loads arbitrary user-supplied paths)."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

from nids.config import PROJECT_ROOT
from nids.models.bundle import NIDSModelBundle

logger = logging.getLogger(__name__)


class AllowlistedModelRegistry:
    """Manages verified trained NIDSModelBundle instances keyed strictly by allowlisted model_id."""

    def __init__(self, registry_path: Path, preload_ids: list[str] | None = None) -> None:
        self.registry_path = registry_path
        self.preload_ids = list(preload_ids or [])
        self._entries: dict[str, dict[str, Any]] = {}
        self._loaded_bundles: dict[str, NIDSModelBundle] = {}

    def initialize(self) -> None:
        """Read allowlisted model manifest and preload configured startup models."""
        self._entries.clear()
        self._loaded_bundles.clear()

        if not self.registry_path.exists():
            logger.warning("Model registry manifest not found at %s", self.registry_path)
            return

        entries = json.loads(self.registry_path.read_text(encoding="utf-8"))
        models_root = (self.registry_path.parent).resolve()

        for entry in entries:
            model_id = str(entry["model_id"])
            bundle_rel = Path(entry["bundle_path"])
            resolved = (
                bundle_rel.resolve()
                if bundle_rel.is_absolute()
                else (PROJECT_ROOT / bundle_rel).resolve()
            )
            # Enforce containment inside artifacts/models directory
            if not str(resolved).startswith(str(models_root)):
                logger.error("Rejected out-of-root bundle path for model_id=%s", model_id)
                continue
            if not resolved.exists():
                logger.warning("Registered bundle missing on disk: %s", resolved)
                continue
            self._entries[model_id] = {**entry, "_resolved_path": resolved}

        for model_id in self.preload_ids:
            if model_id in self._entries:
                self.get_bundle(model_id)
                logger.info("Preloaded model bundle at startup: %s", model_id)

    def list_models(
        self,
        dataset: str | None = None,
        classification_mode: str | None = None,
    ) -> list[dict[str, Any]]:
        """Return metadata for allowlisted models with optional filters."""
        out: list[dict[str, Any]] = []
        for model_id, meta in self._entries.items():
            if dataset and meta.get("dataset") != dataset:
                continue
            if classification_mode and meta.get("classification_mode") != classification_mode:
                continue
            clean = {k: v for k, v in meta.items() if k != "_resolved_path"}
            clean["is_loaded_in_memory"] = model_id in self._loaded_bundles
            out.append(clean)
        return out

    def get_bundle(self, model_id: str) -> NIDSModelBundle:
        """Load and cache an allowlisted bundle by exact model_id; rejects unknown IDs."""
        if model_id not in self._entries:
            raise KeyError(f"Unknown or non-allowlisted model_id: {model_id!r}")
        if model_id not in self._loaded_bundles:
            bundle_path: Path = self._entries[model_id]["_resolved_path"]
            self._loaded_bundles[model_id] = NIDSModelBundle.load(bundle_path)
        return self._loaded_bundles[model_id]

    @property
    def loaded_count(self) -> int:
        return len(self._loaded_bundles)

    @property
    def registered_count(self) -> int:
        return len(self._entries)
