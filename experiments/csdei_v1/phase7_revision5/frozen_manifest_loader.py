"""Verified Phase 7 Freeze Manifest & Evaluation Configuration Loader (Revision 5)."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from experiments.csdei_v1.phase6C_revision2.non_destructive_materializer_v2 import (
    APPROVED_MATERIALIZATION_SPECS,
    EXPECTED_LOCK_MANIFEST_SHA256,
)
from experiments.csdei_v1.phase6C_revision3.append_run_registry import AppendOnlyRunRegistry
from experiments.csdei_v1.phase6C_revision3.checkpoint_selection_evidence import verify_selection_record
from experiments.csdei_v1.phase6C_revision3.immutable_baseline_registry import (
    PINNED_BASELINE_REGISTRY_SHA256,
    verify_baseline_registry_intact,
)
from scripts.registry.canonical_registry import RegistryIntegrityError, sha256_file
from scripts.registry.preprocessing import get_preprocessing_config

FREEZE_DIR_RELPATH = "experiments/csdei_v1/phase7_pre_evaluation_freeze"
YOLO_FREEZE_RELPATH = f"{FREEZE_DIR_RELPATH}/yolo_protocol_b_model_freeze_manifest.json"
PATCHCORE_FREEZE_RELPATH = f"{FREEZE_DIR_RELPATH}/patchcore_a1_a2_model_freeze_manifest.json"
EVAL_PLAN_RELPATH = f"{FREEZE_DIR_RELPATH}/phase7_pre_evaluation_plan.json"
FREEZE_SHA_INDEX_RELPATH = f"{FREEZE_DIR_RELPATH}/freeze_manifests_sha256.json"
RUNNER_V4_RELPATH = "experiments/csdei_v1/phase6C_revision4/test_evaluation_runner_v4.py"
EXPECTED_RUNNER_V4_SHA256 = "f156be385a241b6ca0aa3c642c5a0def83eb8391329aad874805e5354ef1b2c0"

RESEARCH_DISCLOSURES = {
    "protocol_b_split_claim": "Protocol B is image-disjoint only, not confirmed physical-specimen-disjoint.",
    "protocol_b_historical_exposure": (
        "All 484 Protocol B sealed test images have disclosed historical project exposure in Phase 6A "
        "(prior_train_overlap=355, prior_val_overlap=130). Excluded from Phase 6C train/cal_val; "
        "do not report as unseen external generalization data."
    ),
    "seed123_rng_limitation": (
        "YOLO Seed 123 paused after Epoch 78 and resumed from Epoch 79 via last.pt without "
        "serialized Python/NumPy/PyTorch/CUDA RNG states or EarlyStopping patience history."
    ),
    "patchcore_a1_policy": "PatchCore Protocol A1 is strictly threshold-free evaluation only.",
    "patchcore_a2_toothbrush_policy": (
        "PatchCore Protocol A2 toothbrush is NOT_CALIBRATABLE_AT_TARGET_ALPHA (n_cal_normal=12 < 19); "
        "operating-point threshold evaluation is blocked."
    ),
    "metric_separation_policy": (
        "YOLO object-detection metrics (Protocol B) and PatchCore anomaly-detection metrics "
        "(Protocols A1/A2) evaluate different splits and tasks and are not interchangeable."
    ),
}


class FreezeVerificationError(RegistryIntegrityError):
    """Raised when frozen Phase 7 manifests, checkpoints, thresholds, or protected artifacts fail verification."""


def verify_protected_baselines_and_v4(project_root: Path = PROJECT_ROOT) -> dict[str, str]:
    """Verify baseline registry, config lock manifest, and unchanged Revision 4 evaluation runner."""
    root = project_root.resolve()
    base_sha = verify_baseline_registry_intact()
    if base_sha != PINNED_BASELINE_REGISTRY_SHA256:
        raise FreezeVerificationError(f"Baseline registry SHA mismatch: {base_sha} != {PINNED_BASELINE_REGISTRY_SHA256}")

    lock_p = root / "experiments/csdei_v1/phase6C_revision1/final_approved_experiment_configs/config_lock_manifest.json"
    if not lock_p.is_file() or sha256_file(lock_p) != EXPECTED_LOCK_MANIFEST_SHA256:
        raise FreezeVerificationError("config_lock_manifest.json SHA-256 verification failed.")

    v4_p = root / RUNNER_V4_RELPATH
    if not v4_p.is_file() or sha256_file(v4_p) != EXPECTED_RUNNER_V4_SHA256:
        raise FreezeVerificationError(f"Revision 4 test runner altered or missing: {v4_p}")

    return {
        "baseline_registry_sha256": base_sha,
        "config_lock_manifest_sha256": EXPECTED_LOCK_MANIFEST_SHA256,
        "test_evaluation_runner_v4_sha256": EXPECTED_RUNNER_V4_SHA256,
    }


def load_and_verify_freeze_manifests(
    *,
    project_root: Path = PROJECT_ROOT,
    verify_weights_on_disk: bool = True,
) -> dict[str, Any]:
    """Load and cryptographically verify Phase 7 freeze manifests, registries, and selection records."""
    root = project_root.resolve()
    protected = verify_protected_baselines_and_v4(root)
    base_sha = protected["baseline_registry_sha256"]

    idx_p = root / FREEZE_SHA_INDEX_RELPATH
    if not idx_p.is_file():
        raise FreezeVerificationError(f"Missing freeze SHA index: {idx_p}")
    idx_doc = json.loads(idx_p.read_text(encoding="utf-8"))
    for rel_m, exp_sha in idx_doc.get("manifests", {}).items():
        mp = root / rel_m
        if not mp.is_file() or sha256_file(mp) != exp_sha:
            raise FreezeVerificationError(f"Phase 7 freeze manifest hash mismatch: {rel_m}")

    yolo_freeze = json.loads((root / YOLO_FREEZE_RELPATH).read_text(encoding="utf-8"))
    pc_freeze = json.loads((root / PATCHCORE_FREEZE_RELPATH).read_text(encoding="utf-8"))
    plan_doc = json.loads((root / EVAL_PLAN_RELPATH).read_text(encoding="utf-8"))

    # Verify YOLO 3-seed freeze entries
    spec_y = APPROVED_MATERIALIZATION_SPECS["YOLO_PROTOCOL_B"]
    cfg_y_sha = sha256_file(root / spec_y.config_relpath)
    if cfg_y_sha != spec_y.expected_config_sha256:
        raise FreezeVerificationError("YOLO Protocol B locked config SHA mismatch.")
    if yolo_freeze.get("class_mapping_sha256") != spec_y.expected_class_mapping_sha256:
        raise FreezeVerificationError("YOLO class mapping SHA mismatch in freeze manifest.")

    frozen_seeds = [int(m["seed"]) for m in yolo_freeze.get("frozen_models", [])]
    if frozen_seeds != [42, 123, 456]:
        raise FreezeVerificationError(f"Unexpected frozen YOLO seeds: {frozen_seeds}")

    for m in yolo_freeze["frozen_models"]:
        if m.get("frozen_checkpoint_role") != "best_pt_selected_on_cal_val_ONLY":
            raise FreezeVerificationError(f"Invalid frozen checkpoint role for seed {m['seed']}")
        if int(m["verified_num_classes"]) != 73:
            raise FreezeVerificationError(f"Seed {m['seed']} num_classes != 73")
        best_p = root / m["best_checkpoint_path"]
        sel_p = root / m["selection_record_path"]
        reg_p = root / m["run_registry_path"]
        if verify_weights_on_disk:
            if not best_p.is_file() or sha256_file(best_p) != m["best_checkpoint_sha256"]:
                raise FreezeVerificationError(f"YOLO seed {m['seed']} best.pt SHA mismatch: {best_p}")
            reg = AppendOnlyRunRegistry(
                registry_path=reg_p,
                experiment_id=spec_y.experiment_id,
                split_protocol=spec_y.protocol,
                parent_baseline_registry_hash=base_sha,
                experiment_config_hash=cfg_y_sha,
                project_root=root,
            )
            if reg.detect_incomplete_updates():
                raise FreezeVerificationError(f"Incomplete registry updates in {reg_p}")
            reg.verify_and_load()
            verify_selection_record(selection_record_path=sel_p, run_registry=reg, spec=spec_y, project_root=root)

    # Verify PatchCore A1 & A2 freeze entries
    spec_a1 = APPROVED_MATERIALIZATION_SPECS["PATCHCORE_A1"]
    spec_a2 = APPROVED_MATERIALIZATION_SPECS["PATCHCORE_A2"]
    pp_cfg = get_preprocessing_config(pc_freeze["canonical_preprocessing"]["config_id"])
    if pp_cfg.config_id != "patchcore_mvtec_256_rgb_v1":
        raise FreezeVerificationError(f"Unexpected PatchCore preprocessing config: {pp_cfg.config_id}")

    for proto_key, spec_p, expected_thresh_count in (
        ("protocol_a1", spec_a1, 0),
        ("protocol_a2", spec_a2, 14),
    ):
        pblock = pc_freeze[proto_key]
        if int(pblock["models_count"]) != 15:
            raise FreezeVerificationError(f"{proto_key} expected 15 models, got {pblock['models_count']}")
        cfg_sha = sha256_file(root / spec_p.config_relpath)
        if cfg_sha != spec_p.expected_config_sha256:
            raise FreezeVerificationError(f"{proto_key} config SHA mismatch.")
        reg = AppendOnlyRunRegistry(
            registry_path=root / pblock["run_registry_path"],
            experiment_id=spec_p.experiment_id,
            split_protocol=spec_p.protocol,
            parent_baseline_registry_hash=base_sha,
            experiment_config_hash=cfg_sha,
            project_root=root,
        )
        if reg.detect_incomplete_updates():
            raise FreezeVerificationError(f"Incomplete registry updates in {pblock['run_registry_path']}")
        reg_doc = reg.verify_and_load()
        if len(reg_doc["thresholds"]) != expected_thresh_count:
            raise FreezeVerificationError(
                f"{proto_key} threshold count mismatch: {len(reg_doc['thresholds'])} != {expected_thresh_count}"
            )
        if verify_weights_on_disk:
            for item in pblock["models"]:
                ckpt_p = root / item["checkpoint_path"]
                if not ckpt_p.is_file() or sha256_file(ckpt_p) != item["checkpoint_sha256"]:
                    raise FreezeVerificationError(f"{proto_key} checkpoint SHA mismatch: {ckpt_p}")
                verify_selection_record(
                    selection_record_path=root / item["selection_record_path"],
                    run_registry=reg,
                    spec=spec_p,
                    project_root=root,
                )
                if proto_key == "protocol_a2":
                    t_art = item.get("threshold_artifact")
                    if item["category"] == "toothbrush":
                        if t_art is not None or item["calibration_status"] != "NOT_CALIBRATABLE_AT_TARGET_ALPHA":
                            raise FreezeVerificationError("Toothbrush must remain NOT_CALIBRATABLE_AT_TARGET_ALPHA.")
                    else:
                        if t_art is None or sha256_file(root / t_art["artifact_path"]) != t_art["artifact_sha256"]:
                            raise FreezeVerificationError(f"Threshold artifact SHA mismatch for {item['category']}")

    return {
        "protected": protected,
        "freeze_index": idx_doc,
        "yolo_freeze": yolo_freeze,
        "patchcore_freeze": pc_freeze,
        "evaluation_plan": plan_doc,
        "disclosures": RESEARCH_DISCLOSURES,
    }


def build_evaluation_config_manifest(project_root: Path = PROJECT_ROOT) -> dict[str, Any]:
    """Assemble machine-readable evaluation configuration manifest bound to locked Phase 6C configs."""
    bundle = load_and_verify_freeze_manifests(project_root=project_root, verify_weights_on_disk=False)
    yolo_freeze = bundle["yolo_freeze"]
    pc_freeze = bundle["patchcore_freeze"]
    return {
        "schema_version": "phase7_revision5.evaluation_config_manifest.v1",
        "yolo_protocol_b": {
            "experiment_id": yolo_freeze["experiment_id"],
            "split_protocol": yolo_freeze["split_protocol"],
            "seeds": [42, 123, 456],
            "num_classes": 73,
            "class_mapping_sha256": yolo_freeze["class_mapping_sha256"],
            "locked_evaluation_settings": yolo_freeze["locked_evaluation_settings"],
            "metrics_required": [
                "precision",
                "recall",
                "mAP50",
                "mAP50-95",
                "per_class_ap",
                "confusion_matrix",
                "per_class_detection_counts",
                "fp_fn_summary",
            ],
            "ensemble_prohibited": True,
        },
        "patchcore_a1": {
            "experiment_id": pc_freeze["protocol_a1"]["experiment_id"],
            "split_protocol": pc_freeze["protocol_a1"]["split_protocol"],
            "categories_count": 15,
            "evaluation_mode": "THRESHOLD_FREE_ONLY",
            "preprocessing": pc_freeze["canonical_preprocessing"],
            "metrics_required": ["image_auroc", "image_auprc", "pixel_auroc", "pixel_aupro_fpr030"],
            "pixel_aupro_fpr_limit": 0.30,
        },
        "patchcore_a2": {
            "experiment_id": pc_freeze["protocol_a2"]["experiment_id"],
            "split_protocol": pc_freeze["protocol_a2"]["split_protocol"],
            "categories_count": 15,
            "valid_thresholds_count": 14,
            "not_calibratable_categories": ["toothbrush"],
            "preprocessing": pc_freeze["canonical_preprocessing"],
            "threshold_free_metrics": ["image_auroc", "image_auprc", "pixel_auroc", "pixel_aupro_fpr030"],
            "threshold_dependent_metrics_14_calibratable": [
                "normal_false_reject_rate",
                "miss_rate_far",
                "f1",
                "precision",
                "recall",
                "accuracy",
            ],
            "decision_rule": "score > threshold",
            "pixel_aupro_fpr_limit": 0.30,
        },
        "disclosures": RESEARCH_DISCLOSURES,
    }
