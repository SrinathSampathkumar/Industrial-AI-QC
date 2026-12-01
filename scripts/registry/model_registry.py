"""
Model Registry
==============
Thin compatibility adapter backed by CanonicalModelRegistry.
Rejects CLEAN_RESEARCH bypasses, forbids silent LEGACY_DEMO defaults,
enforces SHA-256 verification and backup exclusion, and manages VRAM eviction.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, List, Optional

from anomalib.models import Patchcore

from scripts.registry.calibration import RuntimeMode, parse_runtime_mode
from scripts.registry.canonical_registry import (
    CanonicalModelRegistry,
    LoadedArtifactHandle,
    MVTEC_CATEGORIES,
    QuarantinedArtifactError,
    RegistryIntegrityError,
    is_backup_artifact_path,
)

_PROJECT_ROOT = Path(__file__).resolve().parents[2]
logger = logging.getLogger(__name__)


class ModelRegistry:
    """Adapter over CanonicalModelRegistry (no implicit legacy defaults or bypasses)."""

    _base_dir = _PROJECT_ROOT / "models" / "patchcore"

    def __init__(
        self,
        mode: RuntimeMode | str | None = None,
        registry_path: Path | None = None,
        device_policy: str = "auto",
    ) -> None:
        self.mode = parse_runtime_mode(mode)
        self.device_policy = device_policy
        self._canonical = CanonicalModelRegistry(
            registry_path=registry_path,
            mode=self.mode,
            device_policy=device_policy,
        )
        self._models: Dict[str, Patchcore] = {}
        self._loaded_handles: Dict[str, LoadedArtifactHandle] = {}

        if self.mode == RuntimeMode.LEGACY_DEMO:
            logger.warning(
                "ModelRegistry running in LEGACY_DEMO mode: legacy test-tuned thresholds "
                "and checkpoints are NOT eligible for clean research evaluation."
            )

    @property
    def canonical(self) -> CanonicalModelRegistry:
        return self._canonical

    def list_available(self) -> List[str]:
        """Return active non-backup categories."""
        if not self._base_dir.exists():
            return []
        return sorted(
            folder.name
            for folder in self._base_dir.iterdir()
            if folder.is_dir() and folder.name in MVTEC_CATEGORIES and not is_backup_artifact_path(folder.name)
        )

    def _resolve_latest_checkpoint(self, category: str) -> Optional[Path]:
        """Resolve only via CanonicalModelRegistry (forbidden in CLEAN_RESEARCH)."""
        if self.mode == RuntimeMode.CLEAN_RESEARCH:
            raise QuarantinedArtifactError(
                "Filesystem legacy checkpoint discovery is forbidden in CLEAN_RESEARCH mode; "
                "use CanonicalModelRegistry with explicit model_id and split_protocol."
            )
        try:
            mid = self._canonical.find_legacy_patchcore_model_id(category)
            return self._canonical.resolve_checkpoint(mid, expected_model_family="patchcore", expected_category=category)
        except Exception:
            return None

    def is_trained(self, category: str) -> bool:
        if is_backup_artifact_path(category):
            return False
        if self.mode == RuntimeMode.CLEAN_RESEARCH:
            return False
        try:
            mid = self._canonical.find_legacy_patchcore_model_id(category)
            return self._canonical.resolve_checkpoint(mid, verify_hash=False).is_file()
        except Exception:
            return False

    def get_all_thresholds(self, mode: RuntimeMode | str | None = None) -> dict[str, float]:
        effective_mode = parse_runtime_mode(mode) if mode is not None else self.mode
        if effective_mode == RuntimeMode.CLEAN_RESEARCH:
            raise QuarantinedArtifactError(
                "Legacy models/thresholds/thresholds.json is quarantined "
                "(LEGACY_TEST_TUNED_NOT_ELIGIBLE_FOR_CLEAN_EVALUATION) in CLEAN_RESEARCH mode."
            )
        return {
            cat: self._canonical.get_legacy_threshold(cat)[0]
            for cat in sorted(MVTEC_CATEGORIES)
        }

    def get_threshold(self, category: str, mode: RuntimeMode | str | None = None) -> float:
        effective_mode = parse_runtime_mode(mode) if mode is not None else self.mode
        if effective_mode == RuntimeMode.CLEAN_RESEARCH:
            raise QuarantinedArtifactError(
                f"Legacy threshold for '{category}' in models/thresholds/thresholds.json is quarantined "
                "(LEGACY_TEST_TUNED_NOT_ELIGIBLE_FOR_CLEAN_EVALUATION) in CLEAN_RESEARCH mode."
            )
        val, _ = self._canonical.get_legacy_threshold(category)
        return val

    def get_threshold_with_provenance(self, category: str) -> tuple[float, dict[str, Any]]:
        if self.mode == RuntimeMode.CLEAN_RESEARCH:
            raise QuarantinedArtifactError(
                f"Legacy threshold for '{category}' is prohibited in CLEAN_RESEARCH mode."
            )
        return self._canonical.get_legacy_threshold(category)

    def load_canonical(
        self,
        *,
        model_id: str,
        split_protocol: str,
        category: str,
        require_threshold_calibration: bool = False,
        expected_preprocessing_config_id: str | None = None,
    ) -> LoadedArtifactHandle:
        """Authoritative clean/canonical PatchCore loader."""
        handle = self._canonical.load_model_on_demand(
            model_id,
            split_protocol=split_protocol,
            expected_model_family="patchcore",
            expected_category=category,
            expected_preprocessing_config_id=expected_preprocessing_config_id,
            require_threshold_calibration=require_threshold_calibration,
            device_policy=self.device_policy,
        )
        self._models[category] = handle.model
        self._loaded_handles[category] = handle
        return handle

    def load(self, category: str) -> Patchcore:
        """Load a verified PatchCore model in LEGACY_DEMO mode (forbidden without protocol in CLEAN_RESEARCH)."""
        if self.mode == RuntimeMode.CLEAN_RESEARCH:
            raise RegistryIntegrityError(
                f"Category-only loading ('{category}') without explicit model_id and split_protocol is "
                "prohibited in CLEAN_RESEARCH mode; call CanonicalModelRegistry.load_model_on_demand()."
            )
        cat = category.lower().strip()
        mid = self._canonical.find_legacy_patchcore_model_id(cat)
        handle = self._canonical.load_model_on_demand(
            mid,
            expected_model_family="patchcore",
            expected_category=cat,
            device_policy=self.device_policy,
        )
        self._models[cat] = handle.model
        self._loaded_handles[cat] = handle
        return handle.model

    def get_loaded_handle(self, category: str) -> Optional[LoadedArtifactHandle]:
        return self._loaded_handles.get(category.lower().strip())

    def unload(self, category: str) -> None:
        cat = category.lower().strip()
        handle = self._loaded_handles.pop(cat, None)
        self._models.pop(cat, None)
        if handle is not None:
            self._canonical.unload_model(handle.model_id)

    def clear_cache(self) -> None:
        self._models.clear()
        self._loaded_handles.clear()
        self._canonical.clear_cache()
