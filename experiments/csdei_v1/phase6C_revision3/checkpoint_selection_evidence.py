"""Registry-Backed Checkpoint Selection Evidence (Phase 6C Revision 3).

Creates and verifies provenance-locked checkpoint selection records backed by
AppendOnlyRunRegistry, immutable Phase 6B baseline verification, disk SHA-256
re-verification of the trained checkpoint and cal_val result artifact, and strict
rejection of TBD/NaN/Inf metrics or unverified artifacts.
"""

from __future__ import annotations

import hashlib
import json
import math
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from experiments.csdei_v1.phase6C_revision2.non_destructive_materializer_v2 import (
    APPROVED_MATERIALIZATION_SPECS,
    ApprovedMaterializationSpec,
)
from experiments.csdei_v1.phase6C_revision3.append_run_registry import AppendOnlyRunRegistry
from experiments.csdei_v1.phase6C_revision3.immutable_baseline_registry import (
    PINNED_BASELINE_REGISTRY_SHA256,
    verify_baseline_registry_intact,
)
from scripts.registry.canonical_registry import RegistryIntegrityError, sha256_file, validate_sha256_hex

SELECTION_RECORD_SCHEMA = "phase6c_revision3.checkpoint_selection_record.v1"
REQUIRED_SELECTION_FIELDS = (
    "schema_version",
    "record_id",
    "experiment_id",
    "split_protocol",
    "model_id",
    "checkpoint_path",
    "checkpoint_sha256",
    "config_sha256",
    "manifest_sha256",
    "baseline_registry_sha256",
    "selection_metric",
    "selection_value",
    "best_epoch",
    "cal_val_status",
    "cal_val_result_artifact_path",
    "cal_val_result_artifact_sha256",
    "calibration_record_id",
    "calibration_record_sha256",
    "created_at_utc",
)


class CheckpointSelectionError(RegistryIntegrityError):
    """Raised when checkpoint selection provenance or metric checks fail."""


def _validate_metric(name: str, value: Any) -> float:
    if not isinstance(name, str) or not name.strip() or name.strip().upper() == "TBD":
        raise CheckpointSelectionError(f"Invalid selection_metric {name!r}; must be concrete non-TBD metric name.")
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise CheckpointSelectionError(f"selection_value must be numeric, got {value!r}")
    num = float(value)
    if not math.isfinite(num):
        raise CheckpointSelectionError(f"selection_value must be finite (not NaN/Inf), got {value!r}")
    return num


def _canonical_sha(obj: Any) -> str:
    raw = json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def create_and_register_selection_record(
    *,
    run_registry: AppendOnlyRunRegistry,
    allowlist_key: str,
    model_id: str,
    selection_metric: str,
    selection_value: float,
    best_epoch: int,
    cal_val_result_artifact_path: Path | None,
    selection_record_path: Path,
    calibration_record_id: str | None = None,
    calibration_record_sha256: str | None = None,
    cal_val_status: str = "COMPLETED_CAL_VAL",
    spec_override: ApprovedMaterializationSpec | None = None,
    baseline_registry_path: Path | None = None,
    project_root: Path | None = None,
) -> dict[str, Any]:
    """Create a schema-verified checkpoint selection record and append it to AppendOnlyRunRegistry."""
    spec = spec_override or APPROVED_MATERIALIZATION_SPECS.get(allowlist_key)
    if spec is None:
        raise CheckpointSelectionError(f"Unapproved allowlist_key: {allowlist_key!r}")

    root = (project_root or run_registry.project_root).resolve()
    base_sha = verify_baseline_registry_intact(registry_path=baseline_registry_path)
    if base_sha != PINNED_BASELINE_REGISTRY_SHA256:
        raise CheckpointSelectionError("Baseline registry hash mismatch.")

    # Verify config and manifest integrity on disk
    cfg_path = root / spec.config_relpath
    if not cfg_path.is_file() or sha256_file(cfg_path) != spec.expected_config_sha256:
        raise CheckpointSelectionError(f"Locked config integrity failed for {cfg_path}")
    manifest_path = root / spec.manifest_relpath
    if not manifest_path.is_file() or sha256_file(manifest_path) != spec.expected_manifest_sha256:
        raise CheckpointSelectionError(f"Manifest integrity failed for {manifest_path}")

    numeric_val = _validate_metric(selection_metric, selection_value)
    if not isinstance(best_epoch, int) or isinstance(best_epoch, bool) or best_epoch < 0:
        raise CheckpointSelectionError(f"best_epoch must be non-negative int, got {best_epoch!r}")
    if cal_val_status != "COMPLETED_CAL_VAL" and spec.expected_cal_images > 0:
        raise CheckpointSelectionError(
            f"Protocol {spec.protocol} requires COMPLETED_CAL_VAL, got {cal_val_status!r}."
        )

    # Verify model entry exists in run_registry and disk checkpoint matches exact SHA-256
    run_registry.verify_and_load()
    try:
        model_entry = run_registry.get_model(model_id)
    except KeyError as exc:
        raise CheckpointSelectionError(f"Model {model_id!r} not found in AppendOnlyRunRegistry.") from exc

    if model_entry["split_protocol"] != spec.protocol:
        raise CheckpointSelectionError(
            f"Model {model_id!r} split_protocol={model_entry['split_protocol']!r} != expected {spec.protocol!r}"
        )
    if model_entry["dataset_manifest_hash"] != spec.expected_manifest_sha256:
        raise CheckpointSelectionError("Model entry dataset_manifest_hash does not match locked manifest hash.")

    ckpt_abs = (root / model_entry["checkpoint_path"]).resolve()
    try:
        ckpt_abs.relative_to(root)
    except ValueError as exc:
        raise CheckpointSelectionError(f"Checkpoint escapes project_root: {ckpt_abs}") from exc
    if not ckpt_abs.is_file():
        raise CheckpointSelectionError(f"Selected checkpoint missing on disk: {ckpt_abs}")
    disk_ckpt_sha = sha256_file(ckpt_abs)
    if disk_ckpt_sha != model_entry["checkpoint_sha256"]:
        raise CheckpointSelectionError(
            f"Checkpoint SHA-256 drift for {ckpt_abs}: disk={disk_ckpt_sha} != registry={model_entry['checkpoint_sha256']}"
        )

    # Verify cal_val result artifact when protocol has cal_val
    cal_art_rel: str | None = None
    cal_art_sha: str | None = None
    if spec.expected_cal_images > 0:
        if cal_val_result_artifact_path is None or not cal_val_result_artifact_path.is_file():
            raise CheckpointSelectionError(
                f"Protocol {spec.protocol} requires an existing cal_val_result_artifact_path."
            )
        cal_abs = cal_val_result_artifact_path.resolve()
        try:
            cal_art_rel = cal_abs.relative_to(root).as_posix()
        except ValueError as exc:
            raise CheckpointSelectionError(f"cal_val artifact escapes project root: {cal_abs}") from exc
        cal_art_sha = sha256_file(cal_abs)
        cal_doc = json.loads(cal_abs.read_text(encoding="utf-8"))
        # Refuse NaN/Inf anywhere inside cal_val artifact
        for k, v in cal_doc.items() if isinstance(cal_doc, dict) else []:
            if isinstance(v, float) and not math.isfinite(v):
                raise CheckpointSelectionError(f"Non-finite value in cal_val artifact field {k!r}: {v!r}")

    if spec.protocol == "PROTOCOL_A2_NORMAL_ONLY_CALIBRATION_REFERENCE":
        if not calibration_record_id or not calibration_record_sha256:
            raise CheckpointSelectionError(
                "PatchCore A2 selection record requires registered calibration_record_id and calibration_record_sha256."
            )
        validate_sha256_hex(calibration_record_sha256, "calibration_record_sha256")
        try:
            cal_rec = run_registry.get_record(calibration_record_id)
        except KeyError as exc:
            raise CheckpointSelectionError(
                f"Calibration record {calibration_record_id!r} missing from AppendOnlyRunRegistry."
            ) from exc
        if cal_rec.get("record_sha256") != calibration_record_sha256:
            raise CheckpointSelectionError("Calibration record SHA-256 disagrees with run registry entry.")

    record_id = f"sel_{spec.experiment_id}_{uuid.uuid4().hex[:10]}"
    record_body = {
        "schema_version": SELECTION_RECORD_SCHEMA,
        "record_id": record_id,
        "experiment_id": spec.experiment_id,
        "split_protocol": spec.protocol,
        "model_id": model_id,
        "checkpoint_path": model_entry["checkpoint_path"],
        "checkpoint_sha256": disk_ckpt_sha,
        "config_sha256": spec.expected_config_sha256,
        "manifest_sha256": spec.expected_manifest_sha256,
        "baseline_registry_sha256": base_sha,
        "selection_metric": selection_metric.strip(),
        "selection_value": numeric_val,
        "best_epoch": best_epoch,
        "cal_val_status": cal_val_status,
        "cal_val_result_artifact_path": cal_art_rel,
        "cal_val_result_artifact_sha256": cal_art_sha,
        "calibration_record_id": calibration_record_id,
        "calibration_record_sha256": calibration_record_sha256,
        "created_at_utc": datetime.now(timezone.utc).replace(microsecond=0).isoformat(),
    }
    record_body["record_sha256"] = _canonical_sha(record_body)

    run_registry.register_entries(records=[record_body])
    selection_record_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_p = selection_record_path.with_suffix(f".tmp_{uuid.uuid4().hex[:8]}")
    tmp_p.write_text(json.dumps(record_body, indent=2), encoding="utf-8")
    tmp_p.replace(selection_record_path)
    return record_body


def verify_selection_record(
    *,
    selection_record_path: Path,
    run_registry: AppendOnlyRunRegistry,
    spec: ApprovedMaterializationSpec,
    baseline_registry_path: Path | None = None,
    project_root: Path | None = None,
) -> dict[str, Any]:
    """Strictly verify a checkpoint selection record against disk, run registry, and baseline registry."""
    if not selection_record_path.is_file():
        raise CheckpointSelectionError(f"Selection record missing: {selection_record_path}")
    rec = json.loads(selection_record_path.read_text(encoding="utf-8"))
    for field in REQUIRED_SELECTION_FIELDS:
        if field not in rec:
            raise CheckpointSelectionError(f"Selection record missing required field: {field!r}")
    if rec["schema_version"] != SELECTION_RECORD_SCHEMA:
        raise CheckpointSelectionError(f"Unexpected selection record schema_version: {rec['schema_version']!r}")

    expected_sha = rec.get("record_sha256")
    check_copy = dict(rec)
    check_copy.pop("record_sha256", None)
    if _canonical_sha(check_copy) != expected_sha:
        raise CheckpointSelectionError("Selection record internal record_sha256 mismatch (file tampered).")

    root = (project_root or run_registry.project_root).resolve()
    base_sha = verify_baseline_registry_intact(registry_path=baseline_registry_path)
    if rec["baseline_registry_sha256"] != base_sha or base_sha != PINNED_BASELINE_REGISTRY_SHA256:
        raise CheckpointSelectionError("Selection record baseline_registry_sha256 mismatch.")

    if rec["experiment_id"] != spec.experiment_id or rec["split_protocol"] != spec.protocol:
        raise CheckpointSelectionError("Selection record experiment_id/split_protocol mismatch with spec.")
    if rec["config_sha256"] != spec.expected_config_sha256 or rec["manifest_sha256"] != spec.expected_manifest_sha256:
        raise CheckpointSelectionError("Selection record config/manifest hash mismatch with spec.")
    _validate_metric(rec["selection_metric"], rec["selection_value"])

    run_registry.verify_and_load()
    try:
        reg_rec = run_registry.get_record(rec["record_id"])
    except KeyError as exc:
        raise CheckpointSelectionError(f"Selection record {rec['record_id']!r} not in run registry.") from exc
    if reg_rec != rec:
        raise CheckpointSelectionError("Disk selection record differs from AppendOnlyRunRegistry entry.")

    try:
        model_entry = run_registry.get_model(rec["model_id"])
    except KeyError as exc:
        raise CheckpointSelectionError(f"Selected model {rec['model_id']!r} missing from run registry.") from exc

    ckpt_abs = (root / rec["checkpoint_path"]).resolve()
    if not ckpt_abs.is_file():
        raise CheckpointSelectionError(f"Selected checkpoint missing on disk: {ckpt_abs}")
    disk_ckpt_sha = sha256_file(ckpt_abs)
    if disk_ckpt_sha != rec["checkpoint_sha256"] or disk_ckpt_sha != model_entry["checkpoint_sha256"]:
        raise CheckpointSelectionError("Selected checkpoint SHA-256 mismatch across disk, selection record, and run registry.")

    if spec.expected_cal_images > 0:
        if rec["cal_val_status"] != "COMPLETED_CAL_VAL":
            raise CheckpointSelectionError(f"cal_val_status not COMPLETED_CAL_VAL: {rec['cal_val_status']!r}")
        rel_cal = rec.get("cal_val_result_artifact_path")
        exp_cal_sha = rec.get("cal_val_result_artifact_sha256")
        if not rel_cal or not exp_cal_sha:
            raise CheckpointSelectionError("Selection record missing cal_val_result_artifact reference.")
        cal_abs = (root / rel_cal).resolve()
        if not cal_abs.is_file() or sha256_file(cal_abs) != exp_cal_sha:
            raise CheckpointSelectionError(f"cal_val result artifact missing or tampered: {cal_abs}")

    if spec.protocol == "PROTOCOL_A2_NORMAL_ONLY_CALIBRATION_REFERENCE":
        cal_id = rec.get("calibration_record_id")
        cal_sha = rec.get("calibration_record_sha256")
        if not cal_id or not cal_sha:
            raise CheckpointSelectionError("PatchCore A2 selection missing calibration_record provenance.")
        reg_cal = run_registry.get_record(str(cal_id))
        if reg_cal.get("record_sha256") != cal_sha:
            raise CheckpointSelectionError("PatchCore A2 calibration record mismatch.")

    return rec
