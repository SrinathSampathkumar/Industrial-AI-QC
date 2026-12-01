"""Registered Calibration Provenance Manager (Phase 6C Revision 2).

Refuses caller-supplied calibration_frozen=True claims. Verifies a full
registered calibration record and artifact SHA-256 against CanonicalModelRegistry
and enforces Protocol A1 (no threshold allowed) & A2 toothbrush (no 5% threshold).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.registry.calibration import validate_finite_number
from scripts.registry.canonical_registry import (
    CanonicalModelRegistry,
    RegistryIntegrityError,
    sha256_file,
    validate_sha256_hex,
)

REQUIRED_CAL_RECORD_FIELDS = (
    "schema_version",
    "model_id",
    "checkpoint_sha256",
    "split_protocol",
    "category",
    "calibration_manifest_hash",
    "calibration_method",
    "alpha",
    "threshold",
    "preprocessing_config_hash",
    "calibration_result_artifact_id",
    "calibration_result_artifact_hash",
)


class CalibrationProvenanceError(RuntimeError):
    """Raised when calibration provenance is missing, illegal for protocol, or tampered."""


def create_calibration_record(
    *,
    output_path: Path,
    model_id: str,
    checkpoint_sha256: str,
    split_protocol: str,
    category: str,
    calibration_manifest_hash: str,
    calibration_method: str,
    alpha: float,
    threshold: float,
    preprocessing_config_hash: str,
    calibration_result_artifact_id: str,
    calibration_result_artifact_path: Path,
) -> dict[str, Any]:
    if split_protocol == "PROTOCOL_A1_STANDARD_MVTEC_REFERENCE":
        raise CalibrationProvenanceError("Protocol A1 is threshold-free; threshold calibration records are prohibited.")
    if split_protocol == "PROTOCOL_A2_NORMAL_ONLY_CALIBRATION_REFERENCE" and category == "toothbrush":
        raise CalibrationProvenanceError(
            "Protocol A2 toothbrush (n=12) is NOT_CALIBRATABLE_AT_TARGET_ALPHA at alpha=0.05."
        )
    alpha_v = validate_finite_number(alpha, "alpha")
    thresh_v = validate_finite_number(threshold, "threshold")
    rec = {
        "schema_version": "phase6c_revision2.calibration_record.v1",
        "model_id": model_id,
        "checkpoint_sha256": validate_sha256_hex(checkpoint_sha256, "checkpoint_sha256"),
        "split_protocol": split_protocol,
        "category": category,
        "calibration_manifest_hash": validate_sha256_hex(calibration_manifest_hash, "calibration_manifest_hash"),
        "calibration_method": calibration_method,
        "alpha": alpha_v,
        "threshold": thresh_v,
        "preprocessing_config_hash": validate_sha256_hex(preprocessing_config_hash, "preprocessing_config_hash"),
        "calibration_result_artifact_id": calibration_result_artifact_id,
        "calibration_result_artifact_path": str(calibration_result_artifact_path),
        "calibration_result_artifact_hash": sha256_file(calibration_result_artifact_path),
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(rec, indent=2), encoding="utf-8")
    return rec


def verify_calibration_for_test_gate(
    *,
    split_protocol: str,
    calibration_record_paths: list[Path],
    registry: CanonicalModelRegistry,
    expected_models: dict[str, str],  # model_id -> checkpoint_sha256
    expected_manifest_hash: str,
    expected_preprocessing_config_id: str | None = None,
) -> list[dict[str, Any]]:
    if split_protocol == "PROTOCOL_A1_STANDARD_MVTEC_REFERENCE":
        if calibration_record_paths:
            raise CalibrationProvenanceError("Protocol A1 cannot supply threshold calibration records.")
        return []

    if not calibration_record_paths:
        raise CalibrationProvenanceError(
            f"Protocol '{split_protocol}' requires registered calibration record(s); missing calibration record."
        )

    verified: list[dict[str, Any]] = []
    for p in calibration_record_paths:
        if not p.is_file():
            raise CalibrationProvenanceError(f"Missing calibration record: {p}")
        rec = json.loads(p.read_text(encoding="utf-8"))
        missing = [f for f in REQUIRED_CAL_RECORD_FIELDS if f not in rec]
        if missing:
            raise CalibrationProvenanceError(f"Calibration record missing fields: {missing}")
        mid = rec["model_id"]
        if mid not in expected_models or rec["checkpoint_sha256"] != expected_models[mid]:
            raise CalibrationProvenanceError(f"Calibration record '{mid}' disagrees with finalized checkpoint.")
        if rec["split_protocol"] != split_protocol or rec["calibration_manifest_hash"] != expected_manifest_hash:
            raise CalibrationProvenanceError("Calibration record protocol or manifest hash mismatch.")
        if split_protocol == "PROTOCOL_A2_NORMAL_ONLY_CALIBRATION_REFERENCE" and rec["category"] == "toothbrush":
            raise CalibrationProvenanceError("toothbrush cannot carry an alpha=0.05 threshold under Protocol A2.")
        validate_finite_number(rec["threshold"], "threshold")

        # Cross-verify against CanonicalModelRegistry threshold entry
        t_prov = registry.resolve_threshold_artifact(
            rec["calibration_result_artifact_id"],
            expected_category=rec["category"],
            expected_model_id=mid,
            expected_protocol=split_protocol,
            expected_model_sha256=rec["checkpoint_sha256"],
            expected_preprocessing_config_id=expected_preprocessing_config_id or "patchcore_mvtec_256_rgb_v1",
        )
        if t_prov["artifact_sha256"] != rec["calibration_result_artifact_hash"]:
            raise RegistryIntegrityError("Calibration record artifact hash disagrees with canonical registry.")
        verified.append(rec)
    return verified
