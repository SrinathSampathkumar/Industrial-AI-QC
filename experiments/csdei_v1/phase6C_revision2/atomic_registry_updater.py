"""Atomic Canonical Registry Updater (Phase 6C Revision 2).

Updates canonical_model_registry JSON cleanly using write-to-temp, full
CanonicalModelRegistry schema validation (rejecting duplicate IDs, bad hashes,
A1 threshold injection, or A2 toothbrush threshold injection), fsync, and os.replace().
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.registry.calibration import RuntimeMode
from scripts.registry.canonical_registry import (
    CanonicalModelRegistry,
    RegistryIntegrityError,
    validate_calibration_artifact_entry,
    validate_registry_entry,
)


def atomic_register_artifacts(
    *,
    registry_path: Path,
    project_root: Path = PROJECT_ROOT,
    new_models: list[dict[str, Any]] | None = None,
    new_thresholds: list[dict[str, Any]] | None = None,
) -> dict[str, int]:
    """Atomically register clean trained models & thresholds after full validation."""
    doc = json.loads(registry_path.read_text(encoding="utf-8"))
    models = list(doc.get("models", []))
    thresholds = list(doc.get("thresholds", []))

    existing_model_ids = {str(m["model_id"]) for m in models}
    existing_thresh_ids = {str(t["artifact_id"]) for t in thresholds}

    added_m = 0
    for m in new_models or []:
        validate_registry_entry(m)
        mid = str(m["model_id"])
        if mid in existing_model_ids:
            raise RegistryIntegrityError(f"Duplicate model_id '{mid}' rejected on registry update.")
        existing_model_ids.add(mid)
        models.append(m)
        added_m += 1

    added_t = 0
    for t in new_thresholds or []:
        validate_calibration_artifact_entry(t, kind="threshold")
        if t["split_protocol"] == "PROTOCOL_A1_STANDARD_MVTEC_REFERENCE":
            raise RegistryIntegrityError("Protocol A1 cannot receive threshold calibration artifacts.")
        if t["split_protocol"] == "PROTOCOL_A2_NORMAL_ONLY_CALIBRATION_REFERENCE" and t["category"] == "toothbrush":
            raise RegistryIntegrityError("Protocol A2 toothbrush cannot receive an alpha=0.05 threshold artifact.")
        tid = str(t["artifact_id"])
        if tid in existing_thresh_ids:
            raise RegistryIntegrityError(f"Duplicate threshold artifact_id '{tid}' rejected on registry update.")
        existing_thresh_ids.add(tid)
        thresholds.append(t)
        added_t += 1

    doc["models"] = models
    doc["thresholds"] = thresholds

    tmp_reg = registry_path.with_suffix(".tmp_reg")
    with tmp_reg.open("w", encoding="utf-8") as handle:
        handle.write(json.dumps(doc, indent=2))
        handle.flush()
        os.fsync(handle.fileno())

    try:
        # Validate full atomic candidate before replacing live registry!
        CanonicalModelRegistry(tmp_reg, mode=RuntimeMode.CLEAN_RESEARCH, project_root=project_root)
        # Also verify every newly added checkpoint exists with exact hash on disk
        creg_tmp = CanonicalModelRegistry(tmp_reg, mode=RuntimeMode.CLEAN_RESEARCH, project_root=project_root)
        for m in new_models or []:
            creg_tmp.resolve_checkpoint(
                m["model_id"],
                split_protocol=m["split_protocol"],
                expected_model_family=m["model_family"],
                expected_category=m["category"],
                require_threshold_calibration=False,
            )
        for t in new_thresholds or []:
            creg_tmp.resolve_threshold_artifact(
                t["artifact_id"],
                expected_category=t["category"],
                expected_model_id=t["model_id"],
                expected_protocol=t["split_protocol"],
                expected_model_sha256=t["training_model_sha256"],
                expected_preprocessing_config_id=t["preprocessing_configuration"],
            )
        os.replace(tmp_reg, registry_path)
    finally:
        if tmp_reg.exists():
            tmp_reg.unlink(missing_ok=True)

    return {"added_models": added_m, "added_thresholds": added_t}
