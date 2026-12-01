"""PatchCore A2 Provenance-Locked Calibration Evidence (Phase 6C Revision 3).

Refuses creating any A2 calibration record or threshold artifact unless a verified,
manifest-backed cal_val_scores.json artifact exists on disk with zero test-set
contamination, exact source image SHA-256 links, and strictly finite scores.
Enforces strict `score > threshold` classification at alpha=0.05 and explicitly
marks `toothbrush` as `NOT_CALIBRATABLE_AT_TARGET_ALPHA`.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from experiments.csdei_v1.phase6C_revision2.non_destructive_materializer_v2 import (
    APPROVED_MATERIALIZATION_SPECS,
    ApprovedMaterializationSpec,
)
from experiments.csdei_v1.phase6C_revision3.append_run_registry import AppendOnlyRunRegistry
from experiments.csdei_v1.phase6C_revision3.immutable_baseline_registry import verify_baseline_registry_intact
from scripts.registry.canonical_registry import (
    RegistryIntegrityError,
    sha256_file,
    validate_calibration_artifact_entry,
)

A2_PROTOCOL = "PROTOCOL_A2_NORMAL_ONLY_CALIBRATION_REFERENCE"
TARGET_ALPHA = 0.05
A2_CALIBRATION_RECORD_SCHEMA = "phase6c_revision3.patchcore_a2_calibration_record.v1"
MIN_CALIBRATABLE_SAMPLES = 20  # At alpha=0.05, N < 20 cannot yield strictly <5% false reject on empirical discrete quantile (1/20=0.05)


class PatchCoreA2CalibrationError(RegistryIntegrityError):
    """Raised when PatchCore A2 cal_val provenance, finiteness, or split checks fail."""


def _canon_sha(obj: Any) -> str:
    return hashlib.sha256(
        json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    ).hexdigest()


def calibrate_and_register_a2(
    *,
    run_registry: AppendOnlyRunRegistry,
    model_id: str,
    cal_val_scores_path: Path,
    threshold_output_dir: Path,
    calibration_record_path: Path,
    alpha: float = TARGET_ALPHA,
    spec_override: ApprovedMaterializationSpec | None = None,
    baseline_registry_path: Path | None = None,
    project_root: Path | None = None,
) -> dict[str, Any]:
    """Compute, write, and register provenance-locked PatchCore A2 thresholds & calibration record."""
    if not math.isfinite(alpha) or not (0.0 < alpha < 0.5):
        raise PatchCoreA2CalibrationError(f"Invalid alpha={alpha!r}")

    spec = spec_override or APPROVED_MATERIALIZATION_SPECS["PATCHCORE_A2"]
    if spec.protocol != A2_PROTOCOL:
        raise PatchCoreA2CalibrationError(f"Expected protocol {A2_PROTOCOL!r}, got {spec.protocol!r}")

    root = (project_root or run_registry.project_root).resolve()
    base_sha = verify_baseline_registry_intact(registry_path=baseline_registry_path)

    manifest_path = root / spec.manifest_relpath
    if not manifest_path.is_file() or sha256_file(manifest_path) != spec.expected_manifest_sha256:
        raise PatchCoreA2CalibrationError(f"Manifest integrity check failed: {manifest_path}")

    with manifest_path.open("r", encoding="utf-8", newline="") as fh:
        manifest_rows = list(csv.DictReader(fh))

    expected_cal_by_id: dict[str, dict[str, str]] = {}
    test_ids: set[str] = set()
    for r in manifest_rows:
        img_id = r["image_id"]
        if r["split"] == "cal_val":
            if r["defect_label"] != "good":
                raise PatchCoreA2CalibrationError(f"Non-normal row in A2 cal_val manifest: {img_id}")
            expected_cal_by_id[img_id] = r
        elif r["split"] == "test":
            test_ids.add(img_id)

    if len(expected_cal_by_id) != spec.expected_cal_images or len(expected_cal_by_id) == 0:
        raise PatchCoreA2CalibrationError(
            f"Manifest cal_val count {len(expected_cal_by_id)} != expected {spec.expected_cal_images}"
        )

    if not cal_val_scores_path.is_file():
        raise PatchCoreA2CalibrationError(
            f"Missing cal_val_scores artifact ({cal_val_scores_path}); refusing fabricated calibration."
        )
    scores_doc = json.loads(cal_val_scores_path.read_text(encoding="utf-8"))
    if scores_doc.get("split_protocol") != A2_PROTOCOL or scores_doc.get("model_id") != model_id:
        raise PatchCoreA2CalibrationError("cal_val_scores model_id or split_protocol mismatch.")
    if scores_doc.get("manifest_sha256") != spec.expected_manifest_sha256:
        raise PatchCoreA2CalibrationError("cal_val_scores manifest_sha256 mismatch.")

    entries = scores_doc.get("scores", [])
    if not isinstance(entries, list) or not entries:
        raise PatchCoreA2CalibrationError("cal_val_scores contains empty or non-list scores.")

    run_registry.verify_and_load()
    model_entry = run_registry.get_model(model_id)
    ckpt_abs = (root / model_entry["checkpoint_path"]).resolve()
    if not ckpt_abs.is_file() or sha256_file(ckpt_abs) != model_entry["checkpoint_sha256"]:
        raise PatchCoreA2CalibrationError("A2 checkpoint missing or SHA-256 tampered on disk.")

    by_category: dict[str, list[float]] = {}
    seen_ids: set[str] = set()
    for item in entries:
        img_id = str(item.get("image_id", ""))
        if img_id in test_ids:
            raise PatchCoreA2CalibrationError(f"CONTAMINATION: test image {img_id!r} present in cal_val_scores!")
        if img_id not in expected_cal_by_id:
            raise PatchCoreA2CalibrationError(f"Unrecognized non-cal_val image_id in cal_val_scores: {img_id!r}")
        if img_id in seen_ids:
            raise PatchCoreA2CalibrationError(f"Duplicate image_id in cal_val_scores: {img_id!r}")
        seen_ids.add(img_id)
        m_row = expected_cal_by_id[img_id]
        if item.get("source_sha256") and item["source_sha256"] != m_row["sha256"]:
            raise PatchCoreA2CalibrationError(f"Source image SHA-256 mismatch for cal_val image {img_id!r}")
        raw_score = item.get("score")
        if isinstance(raw_score, bool) or not isinstance(raw_score, (int, float)) or not math.isfinite(float(raw_score)):
            raise PatchCoreA2CalibrationError(f"Non-finite score for {img_id!r}: {raw_score!r}")
        by_category.setdefault(m_row["category"], []).append(float(raw_score))

    if seen_ids != set(expected_cal_by_id.keys()):
        missing = sorted(set(expected_cal_by_id.keys()) - seen_ids)
        raise PatchCoreA2CalibrationError(
            f"cal_val_scores incomplete: {len(seen_ids)} != {len(expected_cal_by_id)}; sample missing={missing[:5]}"
        )

    threshold_output_dir.mkdir(parents=True, exist_ok=True)
    threshold_entries: list[dict[str, Any]] = []
    category_summaries: dict[str, Any] = {}
    cal_scores_sha = sha256_file(cal_val_scores_path)
    cal_scores_rel = cal_val_scores_path.resolve().relative_to(root).as_posix()

    for cat in sorted(by_category):
        vals = sorted(by_category[cat])
        n_cal = len(vals)
        # Explicit toothbrush scientific limitation OR insufficient sample size at target alpha=0.05
        if cat == "toothbrush" or n_cal < MIN_CALIBRATABLE_SAMPLES:
            category_summaries[cat] = {
                "status": "NOT_CALIBRATABLE_AT_TARGET_ALPHA",
                "n_cal_normal": n_cal,
                "target_alpha": alpha,
                "reason": "Too few normal cal_val samples for empirical alpha=0.05 quantile (strict score > threshold).",
            }
            continue

        arr = np.asarray(vals, dtype=np.float64)
        threshold = float(np.quantile(arr, 1.0 - alpha, method="higher"))
        if not math.isfinite(threshold):
            raise PatchCoreA2CalibrationError(f"Non-finite computed threshold for {cat!r}")
        false_rejects = sum(1 for v in vals if v > threshold)
        observed_frr = false_rejects / float(n_cal)

        t_doc = {
            "category": cat,
            "model_id": model_id,
            "split_protocol": A2_PROTOCOL,
            "threshold_value": threshold,
            "decision_rule": "score > threshold",
            "target_alpha": alpha,
            "observed_cal_val_false_reject_rate": observed_frr,
            "n_cal_normal": n_cal,
            "cal_val_scores_path": cal_scores_rel,
            "cal_val_scores_sha256": cal_scores_sha,
            "manifest_sha256": spec.expected_manifest_sha256,
        }
        t_path = (threshold_output_dir / f"{cat}_a2_threshold.json").resolve()
        tmp_t = t_path.with_suffix(f".tmp_{uuid.uuid4().hex[:8]}")
        tmp_t.write_text(json.dumps(t_doc, indent=2), encoding="utf-8")
        tmp_t.replace(t_path)

        t_rel = t_path.relative_to(root).as_posix()
        art_entry = {
            "artifact_id": f"thresh_{spec.experiment_id}_{cat}",
            "artifact_path": t_rel,
            "artifact_sha256": sha256_file(t_path),
            "category": cat,
            "model_id": model_id,
            "split_protocol": A2_PROTOCOL,
            "calibration_manifest_hash": spec.expected_manifest_sha256,
            "calibration_method": f"empirical_normal_quantile_strict_gt_alpha_{alpha}",
            "target_normal_false_reject_rate": alpha,
            "training_model_sha256": model_entry["checkpoint_sha256"],
            "preprocessing_configuration": model_entry["preprocessing_configuration"],
            "creation_metadata": {
                "created_at_utc": datetime.now(timezone.utc).replace(microsecond=0).isoformat(),
                "n_cal_normal": n_cal,
                "observed_cal_val_false_reject_rate": observed_frr,
                "cal_val_scores_sha256": cal_scores_sha,
            },
        }
        validate_calibration_artifact_entry(art_entry, kind="threshold")
        threshold_entries.append(art_entry)
        category_summaries[cat] = {
            "status": "CALIBRATED",
            "artifact_id": art_entry["artifact_id"],
            "artifact_path": t_rel,
            "artifact_sha256": art_entry["artifact_sha256"],
            "threshold_value": threshold,
            "n_cal_normal": n_cal,
            "observed_cal_val_false_reject_rate": observed_frr,
        }

    cal_record_id = f"calrec_{spec.experiment_id}_{uuid.uuid4().hex[:10]}"
    cal_record = {
        "record_id": cal_record_id,
        "schema_version": A2_CALIBRATION_RECORD_SCHEMA,
        "experiment_id": spec.experiment_id,
        "split_protocol": A2_PROTOCOL,
        "model_id": model_id,
        "checkpoint_sha256": model_entry["checkpoint_sha256"],
        "baseline_registry_sha256": base_sha,
        "manifest_sha256": spec.expected_manifest_sha256,
        "cal_val_scores_path": cal_scores_rel,
        "cal_val_scores_sha256": cal_scores_sha,
        "target_alpha": alpha,
        "decision_rule": "score > threshold",
        "categories": category_summaries,
        "created_at_utc": datetime.now(timezone.utc).replace(microsecond=0).isoformat(),
    }
    cal_record["record_sha256"] = _canon_sha(cal_record)

    # Register BOTH per-category threshold artifacts AND the calibration provenance record atomically
    run_registry.register_entries(thresholds=threshold_entries, records=[cal_record])

    calibration_record_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_r = calibration_record_path.with_suffix(f".tmp_{uuid.uuid4().hex[:8]}")
    tmp_r.write_text(json.dumps(cal_record, indent=2), encoding="utf-8")
    tmp_r.replace(calibration_record_path)
    return cal_record
