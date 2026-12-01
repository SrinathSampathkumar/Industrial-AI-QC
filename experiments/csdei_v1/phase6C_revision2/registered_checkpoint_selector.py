"""Registered Checkpoint Selection Provenance Manager (Phase 6C Revision 2).

Refuses caller-supplied claims like selection_split='cal_val'. Requires an immutable,
SHA-256-verified selection record anchored to the canonical registry, config hash,
training manifest hash, and cal_val validation artifact hash.
"""

from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.registry.canonical_registry import (
    CanonicalModelRegistry,
    RegistryIntegrityError,
    sha256_file,
    validate_sha256_hex,
)

REQUIRED_SELECTION_FIELDS = (
    "schema_version",
    "experiment_id",
    "split_protocol",
    "config_hash",
    "model_id",
    "checkpoint_sha256",
    "training_manifest_hash",
    "validation_manifest_hash",
    "validation_result_hash",
    "selection_split",
    "selection_metric",
    "selection_timestamp",
)


class CheckpointSelectionError(RuntimeError):
    """Raised when checkpoint selection provenance is missing, incomplete, or mismatched."""


def create_checkpoint_selection_record(
    *,
    output_path: Path,
    experiment_id: str,
    split_protocol: str,
    config_hash: str,
    model_id: str,
    checkpoint_path: Path,
    training_manifest_hash: str,
    validation_manifest_hash: str,
    validation_result_path: Path,
    selection_split: str,
    selection_metric: str,
    selection_value: float | None = None,
) -> dict[str, Any]:
    if selection_split not in {"cal_val", "train_only_a1"}:
        raise CheckpointSelectionError(
            f"Illegal selection_split={selection_split!r}; final test split can NEVER select checkpoints."
        )
    val_doc = json.loads(validation_result_path.read_text(encoding="utf-8"))
    val_dump = json.dumps(val_doc, sort_keys=True)
    if "test_metrics" in val_dump or val_doc.get("test_split_accessed") is True:
        raise CheckpointSelectionError("Validation artifact illegally references test metrics.")

    record = {
        "schema_version": "phase6c_revision2.checkpoint_selection.v1",
        "experiment_id": experiment_id,
        "split_protocol": split_protocol,
        "config_hash": validate_sha256_hex(config_hash, "config_hash"),
        "model_id": model_id,
        "checkpoint_sha256": sha256_file(checkpoint_path),
        "training_manifest_hash": validate_sha256_hex(training_manifest_hash, "training_manifest_hash"),
        "validation_manifest_hash": validate_sha256_hex(validation_manifest_hash, "validation_manifest_hash"),
        "validation_result_path": str(validation_result_path),
        "validation_result_hash": sha256_file(validation_result_path),
        "selection_split": selection_split,
        "selection_metric": selection_metric,
        "selection_value": selection_value,
        "selection_timestamp": datetime.now(timezone.utc).replace(microsecond=0).isoformat(),
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(record, indent=2), encoding="utf-8")
    return record


def verify_checkpoint_selection_record(
    *,
    record_path: Path,
    registry: CanonicalModelRegistry,
    expected_experiment_id: str,
    expected_protocol: str,
    expected_config_hash: str,
    expected_manifest_hash: str,
    expected_model_id: str,
    expected_checkpoint_sha256: str,
) -> dict[str, Any]:
    if not record_path.is_file():
        raise CheckpointSelectionError(f"Missing checkpoint selection record: {record_path}")
    rec = json.loads(record_path.read_text(encoding="utf-8"))
    missing = [f for f in REQUIRED_SELECTION_FIELDS if f not in rec]
    if missing:
        raise CheckpointSelectionError(f"Checkpoint selection record missing fields: {missing}")
    if rec["experiment_id"] != expected_experiment_id:
        raise CheckpointSelectionError("Selection record experiment_id mismatch.")
    if rec["split_protocol"] != expected_protocol:
        raise CheckpointSelectionError("Selection record split_protocol mismatch.")
    if rec["config_hash"] != expected_config_hash:
        raise CheckpointSelectionError("Selection record config_hash mismatch.")
    if rec["training_manifest_hash"] != expected_manifest_hash or rec["validation_manifest_hash"] != expected_manifest_hash:
        raise CheckpointSelectionError("Selection record manifest hash mismatch.")
    if rec["selection_split"] not in {"cal_val", "train_only_a1"}:
        raise CheckpointSelectionError(f"Invalid selection_split in record: {rec['selection_split']!r}")
    if rec["model_id"] != expected_model_id or rec["checkpoint_sha256"] != expected_checkpoint_sha256:
        raise CheckpointSelectionError("Selection record model_id/checkpoint_sha256 disagrees with selected checkpoint.")

    # Cross-check against CanonicalModelRegistry entry AND live checkpoint SHA-256 on disk
    entry = registry.get_entry(expected_model_id)
    if entry["checkpoint_sha256"] != expected_checkpoint_sha256:
        raise RegistryIntegrityError(
            f"Canonical registry checkpoint SHA mismatch for '{expected_model_id}'."
        )
    registry.resolve_checkpoint(
        expected_model_id,
        split_protocol=expected_protocol,
        require_threshold_calibration=False,
        verify_hash=True,
    )
    val_res_p = Path(rec["validation_result_path"])
    if not val_res_p.is_file() or sha256_file(val_res_p) != rec["validation_result_hash"]:
        raise CheckpointSelectionError("Validation result hash mismatch against disk.")
    return rec
