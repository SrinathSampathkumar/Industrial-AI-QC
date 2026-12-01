"""Build the separate application runtime model registry from frozen research manifests.

Reads ONLY the frozen Phase 7 manifests and datasets_yolo class mapping YAML,
verifies every SHA-256 and file on disk, preserves strict separation from
experiments/csdei_v1/phase6B_revision1/canonical_model_registry.json, and writes
configs/application_model_registry.json.
"""

from __future__ import annotations

import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.registry.canonical_registry import (  # noqa: E402
    APPROVED_PROTOCOLS,
    DEFAULT_CANONICAL_REGISTRY_PATH,
    sha256_file,
    validate_calibration_artifact_entry,
    validate_registry_entry,
)
from scripts.registry.preprocessing import get_preprocessing_config  # noqa: E402

YOLO_FREEZE_MANIFEST = (
    PROJECT_ROOT
    / "experiments"
    / "csdei_v1"
    / "phase7_pre_evaluation_freeze"
    / "yolo_protocol_b_model_freeze_manifest.json"
)
PATCHCORE_FREEZE_MANIFEST = (
    PROJECT_ROOT
    / "experiments"
    / "csdei_v1"
    / "phase7_pre_evaluation_freeze"
    / "patchcore_a1_a2_model_freeze_manifest.json"
)
OUT_PATH = PROJECT_ROOT / "configs" / "application_model_registry.json"


def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def build_application_registry(project_root: Path = PROJECT_ROOT, out_path: Path = OUT_PATH) -> dict[str, Any]:
    base_reg = _load_json(
        project_root / "experiments" / "csdei_v1" / "phase6B_revision1" / "canonical_model_registry.json"
    )
    yolo_freeze = _load_json(
        project_root
        / "experiments"
        / "csdei_v1"
        / "phase7_pre_evaluation_freeze"
        / "yolo_protocol_b_model_freeze_manifest.json"
    )
    pc_freeze = _load_json(
        project_root
        / "experiments"
        / "csdei_v1"
        / "phase7_pre_evaluation_freeze"
        / "patchcore_a1_a2_model_freeze_manifest.json"
    )

    class_yaml_rel = str(yolo_freeze["class_mapping_path"])
    class_yaml_path = project_root / class_yaml_rel
    class_yaml_sha = sha256_file(class_yaml_path)
    expected_class_sha = str(yolo_freeze["class_mapping_sha256"])
    if class_yaml_sha != expected_class_sha:
        raise RuntimeError(
            f"Class mapping YAML SHA mismatch: expected={expected_class_sha}, actual={class_yaml_sha}"
        )
    parsed_yaml = yaml.safe_load(class_yaml_path.read_text(encoding="utf-8"))
    raw_names = parsed_yaml.get("names") or {}
    if isinstance(raw_names, list):
        names_dict = {str(idx): str(name) for idx, name in enumerate(raw_names)}
    else:
        names_dict = {str(int(k)): str(v) for k, v in raw_names.items()}
    if len(names_dict) != 73:
        raise RuntimeError(f"Expected 73 classes in {class_yaml_rel}, got {len(names_dict)}")

    binary_class_hash = base_reg["class_mappings"]["binary_2class"]["hash"]
    prep_cfg_dict = get_preprocessing_config("patchcore_mvtec_256_rgb_v1")

    models: list[dict[str, Any]] = []
    thresholds: list[dict[str, Any]] = []

    # 1. Frozen YOLO11s Protocol B best.pt checkpoints (Seeds 42, 123, 456)
    yolo_proto = str(yolo_freeze["split_protocol"])
    yolo_manifest_sha = str(yolo_freeze["manifest_sha256"])
    for ym in yolo_freeze["frozen_models"]:
        rel = str(ym["best_checkpoint_path"])
        abs_p = project_root / rel
        if not abs_p.is_file():
            raise FileNotFoundError(f"Missing frozen YOLO checkpoint: {abs_p}")
        actual_sha = sha256_file(abs_p)
        if actual_sha != ym["best_checkpoint_sha256"]:
            raise RuntimeError(
                f"YOLO checkpoint SHA mismatch for {ym['model_id']}: expected={ym['best_checkpoint_sha256']}, actual={actual_sha}"
            )
        entry = {
            "model_id": str(ym["model_id"]),
            "model_family": "yolo",
            "architecture": "YOLO11s",
            "model_version": f"phase6c_proto_b_seed{ym['seed']}_v1",
            "checkpoint_path": rel,
            "checkpoint_sha256": actual_sha,
            "category": "mvtec_73",
            "num_classes": 73,
            "dataset_id": "phase6a_rev1:protocol_b",
            "dataset_manifest_hash": yolo_manifest_sha,
            "split_protocol": yolo_proto,
            "training_split": "train",
            "calibration_split": "cal_val",
            "evaluation_split": "test",
            "training_seed": int(ym["seed"]),
            "input_resolution": "640x640",
            "preprocessing_configuration": "yolo_ultralytics_letterbox",
            "class_mapping_hash": class_yaml_sha,
            "scaler_reference": {"path": None, "eligibility": "N/A"},
            "threshold_reference": {"path": None, "eligibility": "N/A"},
            "calibration_method": "cal_val_best_pt_selection",
            "training_provenance": {
                "experiment_id": str(yolo_freeze["experiment_id"]),
                "selection_record_id": str(ym["selection_record_id"]),
                "best_epoch": int(ym["best_epoch"]),
                "frozen_checkpoint_role": str(ym["frozen_checkpoint_role"]),
                "seed": int(ym["seed"]),
            },
            "artifact_eligibility": "CLEAN_TRAINED_CHECKPOINT",
            "protocol_eligibility": {yolo_proto: "ELIGIBLE"},
            "creation_timestamp": str(yolo_freeze["created_at_utc"]),
            "software_versions": {"python": "3.12.0", "torch": "2.5.1+cu121"},
        }
        validate_registry_entry(entry)
        models.append(entry)

    # 2. Frozen PatchCore A1 (threshold-free reference, 15 categories)
    a1 = pc_freeze["protocol_a1"]
    a1_proto = str(a1["split_protocol"])
    a1_manifest_sha = str(a1["manifest_sha256"])
    for pm in a1["models"]:
        rel = str(pm["checkpoint_path"])
        abs_p = project_root / rel
        if not abs_p.is_file():
            raise FileNotFoundError(f"Missing frozen PatchCore A1 checkpoint: {abs_p}")
        actual_sha = sha256_file(abs_p)
        if actual_sha != pm["checkpoint_sha256"]:
            raise RuntimeError(f"PatchCore A1 SHA mismatch for {pm['model_id']}")
        entry = {
            "model_id": str(pm["model_id"]),
            "model_family": "patchcore",
            "architecture": "Patchcore(wide_resnet50_2; layers=[layer2,layer3])",
            "model_version": "phase6c_a1_v1",
            "checkpoint_path": rel,
            "checkpoint_sha256": actual_sha,
            "category": str(pm["category"]),
            "num_classes": 2,
            "dataset_id": f"phase6a_rev1:patchcore_a1:{pm['category']}",
            "dataset_manifest_hash": a1_manifest_sha,
            "split_protocol": a1_proto,
            "training_split": "train_normal",
            "calibration_split": "none",
            "evaluation_split": "official_test",
            "training_seed": 42,
            "input_resolution": "256x256",
            "preprocessing_configuration": "patchcore_mvtec_256_rgb_v1",
            "class_mapping_hash": binary_class_hash,
            "scaler_reference": {"path": None, "eligibility": "CLEAN_NONE"},
            "threshold_reference": {"path": None, "eligibility": "THRESHOLD_FREE_ONLY"},
            "calibration_method": "THRESHOLD_FREE_ONLY",
            "training_provenance": {
                "experiment_id": str(a1["experiment_id"]),
                "selection_record_id": str(pm["selection_record_id"]),
            },
            "artifact_eligibility": "CLEAN_TRAINED_CHECKPOINT",
            "protocol_eligibility": {a1_proto: "ELIGIBLE_THRESHOLD_FREE_ONLY"},
            "creation_timestamp": str(pc_freeze["created_at_utc"]),
            "software_versions": {"python": "3.12.0", "torch": "2.5.1+cu121", "anomalib": "2.5.0"},
        }
        validate_registry_entry(entry)
        models.append(entry)

    # 3. Frozen PatchCore A2 (normal-only conformal calibration, 14 calibrated + toothbrush NOT_CALIBRATABLE_AT_TARGET_ALPHA)
    a2 = pc_freeze["protocol_a2"]
    a2_proto = str(a2["split_protocol"])
    a2_manifest_sha = str(a2["manifest_sha256"])
    for pm in a2["models"]:
        rel = str(pm["checkpoint_path"])
        abs_p = project_root / rel
        if not abs_p.is_file():
            raise FileNotFoundError(f"Missing frozen PatchCore A2 checkpoint: {abs_p}")
        actual_sha = sha256_file(abs_p)
        if actual_sha != pm["checkpoint_sha256"]:
            raise RuntimeError(f"PatchCore A2 SHA mismatch for {pm['model_id']}")

        cat = str(pm["category"])
        cal_status = str(pm["calibration_status"])
        ta = pm.get("threshold_artifact")
        if ta is not None and cal_status == "CALIBRATED_NORMAL_ONLY":
            t_rel = str(ta["artifact_path"])
            t_abs = project_root / t_rel
            if not t_abs.is_file():
                raise FileNotFoundError(f"Missing frozen threshold file: {t_abs}")
            t_actual_sha = sha256_file(t_abs)
            if t_actual_sha != ta["artifact_sha256"]:
                raise RuntimeError(f"Threshold JSON SHA mismatch for {cat}")
            t_payload = _load_json(t_abs)
            if float(t_payload["threshold_value"]) != float(ta["threshold_value"]):
                raise RuntimeError(f"Threshold value mismatch for {cat}")

            thresh_ref = {
                "path": t_rel,
                "artifact_id": str(ta["artifact_id"]),
                "eligibility": "CALIBRATED_NORMAL_ONLY",
                "threshold_value": float(ta["threshold_value"]),
            }
            proto_elig = {a2_proto: "ELIGIBLE"}
            t_entry = {
                "artifact_id": str(ta["artifact_id"]),
                "artifact_path": t_rel,
                "artifact_sha256": t_actual_sha,
                "category": cat,
                "model_id": str(pm["model_id"]),
                "split_protocol": a2_proto,
                "calibration_manifest_hash": a2_manifest_sha,
                "calibration_method": "NORMAL_ONLY_ORDER_STATISTIC_CONFORMAL_QUANTILE",
                "target_normal_false_reject_rate": float(ta["alpha"]),
                "training_model_sha256": actual_sha,
                "preprocessing_configuration": "patchcore_mvtec_256_rgb_v1",
                "creation_metadata": {
                    "calibration_record_id": str(pm["calibration_record_id"]),
                    "calibration_record_sha256": str(pm["calibration_record_sha256"]),
                    "n_cal_normal": int(ta["n_cal_normal"]),
                    "order_statistic_k": int(ta["order_statistic_k"]),
                    "decision_rule": str(ta["decision_rule"]),
                    "threshold_value": float(ta["threshold_value"]),
                },
            }
            validate_calibration_artifact_entry(t_entry, kind="threshold")
            thresholds.append(t_entry)
        else:
            # Toothbrush has insufficient normal calibration samples at alpha=0.05
            thresh_ref = {
                "path": None,
                "artifact_id": None,
                "eligibility": cal_status,
            }
            proto_elig = {a2_proto: "ELIGIBLE_THRESHOLD_FREE_ONLY"}

        entry = {
            "model_id": str(pm["model_id"]),
            "model_family": "patchcore",
            "architecture": "Patchcore(wide_resnet50_2; layers=[layer2,layer3])",
            "model_version": "phase6c_a2_v1",
            "checkpoint_path": rel,
            "checkpoint_sha256": actual_sha,
            "category": cat,
            "num_classes": 2,
            "dataset_id": f"phase6a_rev1:patchcore_a2:{cat}",
            "dataset_manifest_hash": a2_manifest_sha,
            "split_protocol": a2_proto,
            "training_split": "train_normal",
            "calibration_split": "cal_val_normal",
            "evaluation_split": "official_test",
            "training_seed": 42,
            "input_resolution": "256x256",
            "preprocessing_configuration": "patchcore_mvtec_256_rgb_v1",
            "class_mapping_hash": binary_class_hash,
            "scaler_reference": {"path": None, "eligibility": "NO_MINMAX_OR_ROBUST_SCALER"},
            "threshold_reference": thresh_ref,
            "calibration_method": "NORMAL_ONLY_ORDER_STATISTIC_CONFORMAL_QUANTILE",
            "calibration_status": cal_status,
            "operating_point_evaluation_policy": str(pm["operating_point_evaluation_policy"]),
            "training_provenance": {
                "experiment_id": str(a2["experiment_id"]),
                "selection_record_id": str(pm["selection_record_id"]),
                "calibration_record_id": str(pm["calibration_record_id"]),
            },
            "artifact_eligibility": "CLEAN_TRAINED_CHECKPOINT",
            "protocol_eligibility": proto_elig,
            "creation_timestamp": str(pc_freeze["created_at_utc"]),
            "software_versions": {"python": "3.12.0", "torch": "2.5.1+cu121", "anomalib": "2.5.0"},
        }
        validate_registry_entry(entry)
        models.append(entry)

    registry_doc = {
        "schema_version": "application.model_registry.v1",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "purpose": "Separate runtime model registry for the Industrial AI QC web application (read-only references to frozen Phase 6C artifacts).",
        "benchmark_demo_disclosure": (
            "Benchmark models (YOLO11s Protocol B seeds 42/123/456, PatchCore A1 threshold-free, "
            "PatchCore A2 normal-only calibrated) are loaded via configs/application_model_registry.json "
            "without altering protected research registries or thresholds."
        ),
        "source_freeze_manifests": {
            "yolo_freeze_manifest_path": "experiments/csdei_v1/phase7_pre_evaluation_freeze/yolo_protocol_b_model_freeze_manifest.json",
            "yolo_freeze_manifest_sha256": sha256_file(project_root / "experiments/csdei_v1/phase7_pre_evaluation_freeze/yolo_protocol_b_model_freeze_manifest.json"),
            "patchcore_freeze_manifest_path": "experiments/csdei_v1/phase7_pre_evaluation_freeze/patchcore_a1_a2_model_freeze_manifest.json",
            "patchcore_freeze_manifest_sha256": sha256_file(project_root / "experiments/csdei_v1/phase7_pre_evaluation_freeze/patchcore_a1_a2_model_freeze_manifest.json"),
            "phase6b_baseline_registry_sha256": sha256_file(DEFAULT_CANONICAL_REGISTRY_PATH),
        },
        "approved_protocols": base_reg["approved_protocols"],
        "preprocessing_configs": {
            "patchcore_mvtec_256_rgb_v1": {
                "config_id": prep_cfg_dict.config_id,
                "resize_height": prep_cfg_dict.resize_height,
                "resize_width": prep_cfg_dict.resize_width,
                "interpolation": prep_cfg_dict.interpolation,
                "antialias": prep_cfg_dict.antialias,
                "channel_order": prep_cfg_dict.channel_order,
                "tensor_dtype": prep_cfg_dict.tensor_dtype,
                "input_range": list(prep_cfg_dict.input_range),
                "mean": list(prep_cfg_dict.mean),
                "std": list(prep_cfg_dict.std),
                "crop_or_padding": prep_cfg_dict.crop_or_padding,
                "center_crop_size": prep_cfg_dict.center_crop_size,
            }
        },
        "calibration_policy": base_reg["calibration_policy"],
        "class_mappings": {
            "mvtec_73": {
                "num_classes": 73,
                "hash": class_yaml_sha,
                "source_yaml": class_yaml_rel,
                "names": names_dict,
            },
            "binary_2class": base_reg["class_mappings"]["binary_2class"],
        },
        "models": models,
        "thresholds": thresholds,
        "scalers": [],
    }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(registry_doc, indent=2) + "\n", encoding="utf-8")
    return registry_doc


if __name__ == "__main__":
    doc = build_application_registry()
    print(
        f"Built {OUT_PATH.relative_to(PROJECT_ROOT)}: "
        f"{len(doc['models'])} models, {len(doc['thresholds'])} thresholds."
    )
