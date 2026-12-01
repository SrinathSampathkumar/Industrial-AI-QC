"""
PatchCore Score Scaler
======================

Loads verified category-specific MinMax scalers through CanonicalModelRegistry.
Prohibits unverified scaler directories, legacy scalers in CLEAN_RESEARCH mode,
and unvalidated joblib payloads.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import joblib

from scripts.registry.calibration import RuntimeMode, parse_runtime_mode, validate_finite_number
from scripts.registry.canonical_registry import (
    CanonicalModelRegistry,
    QuarantinedArtifactError,
    RegistryIntegrityError,
    resolve_safe_project_path,
    sha256_file,
    validate_loaded_scaler_object,
)

logger = logging.getLogger(__name__)


class ScoreScaler:
    """Verified scaler loader backed by CanonicalModelRegistry."""

    def __init__(
        self,
        mode: RuntimeMode | str | None = None,
        registry: CanonicalModelRegistry | None = None,
        scaler_dir: Path | None = None,
    ) -> None:
        self.mode = parse_runtime_mode(mode)
        if scaler_dir is not None:
            raise RegistryIntegrityError(
                f"Arbitrary custom scaler_dir ({scaler_dir}) is prohibited; "
                "scalers must be resolved through CanonicalModelRegistry."
            )
        self.project_root = Path(__file__).resolve().parents[2]
        self._canonical = registry or CanonicalModelRegistry(mode=self.mode, project_root=self.project_root)
        self.cache: dict[str, Any] = {}
        self.provenance_cache: dict[str, dict[str, Any]] = {}

    def load(
        self,
        category: str,
        *,
        scaler_artifact_id: str | None = None,
        expected_model_id: str | None = None,
        expected_protocol: str | None = None,
        expected_model_sha256: str | None = None,
        expected_preprocessing_config_id: str = "patchcore_mvtec_256_rgb_v1",
    ) -> Any:
        cat = category.lower().strip()
        if self.mode == RuntimeMode.CLEAN_RESEARCH:
            if scaler_artifact_id is None:
                raise QuarantinedArtifactError(
                    f"Legacy scaler '{cat}_scaler.pkl' in models/scalers/ is quarantined "
                    "(LEGACY_TEST_TUNED_NOT_ELIGIBLE_FOR_CLEAN_EVALUATION) in CLEAN_RESEARCH mode."
                )
            if not expected_model_id or not expected_protocol or not expected_model_sha256:
                raise RegistryIntegrityError(
                    "Clean scaler loading requires expected_model_id, expected_protocol, and expected_model_sha256."
                )
            scaler_obj, prov = self._canonical.resolve_and_load_scaler_artifact(
                scaler_artifact_id,
                expected_category=cat,
                expected_model_id=expected_model_id,
                expected_protocol=expected_protocol,
                expected_model_sha256=expected_model_sha256,
                expected_preprocessing_config_id=expected_preprocessing_config_id,
            )
            self.cache[cat] = scaler_obj
            self.provenance_cache[cat] = prov
            return scaler_obj

        # LEGACY_DEMO: must still verify SHA-256 against canonical registry metadata & validate schema
        if cat not in self.cache:
            meta = self._canonical.get_legacy_scaler_metadata(cat)
            rel_path = str(meta["artifact_path"])
            scaler_path = resolve_safe_project_path(
                self.project_root,
                rel_path,
                allowed_extensions=frozenset({".pkl"}),
                field_name=f"legacy_scaler[{cat}]",
            )
            if not scaler_path.is_file():
                raise FileNotFoundError(f"Scaler not found: {scaler_path}")
            actual_sha = sha256_file(scaler_path)
            expected_sha = meta.get("artifact_sha256")
            if expected_sha and actual_sha != expected_sha:
                raise RegistryIntegrityError(
                    f"SHA-256 mismatch for legacy scaler '{rel_path}': expected={expected_sha}, actual={actual_sha}"
                )
            logger.warning(
                "LEGACY_DEMO mode: loading test-tuned scaler '%s' (sha256=%s; not eligible for clean research).",
                rel_path,
                actual_sha[:12],
            )
            scaler_obj = joblib.load(scaler_path)
            validate_loaded_scaler_object(scaler_obj, rel_path)
            self.cache[cat] = scaler_obj
            self.provenance_cache[cat] = {
                "artifact_id": meta["artifact_id"],
                "artifact_sha256": actual_sha,
                "artifact_path": rel_path,
            }
        return self.cache[cat]

    def normalize(
        self,
        score: float,
        category: str,
        **load_kwargs: Any,
    ) -> float:
        finite_score = validate_finite_number(score, name="raw_score")
        scaler = self.load(category, **load_kwargs)
        value = float(scaler.transform([[finite_score]])[0][0])
        finite_scaled = validate_finite_number(value, name="scaled_score")
        return float(max(0.0, min(100.0, finite_scaled)))
