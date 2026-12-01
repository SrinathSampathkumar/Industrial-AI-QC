"""Phase 6C Revision 2 — Governed PatchCore Training Runner v2.

Enforces allowlist-only materialization, 4 GB RAM preflight, single-GPU lock,
workers=0, batch_size=16 (A1) / 8 (A2), sequential category unloading,
A2 conformal threshold registration (no MinMaxScaler/RobustScaler, no toothbrush 5% threshold),
A1 threshold-free restriction, registered selection records, and atomic canonical registry updates.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from experiments.csdei_v1.phase6C_revision2.atomic_registry_updater import atomic_register_artifacts
from experiments.csdei_v1.phase6C_revision2.non_destructive_materializer_v2 import (
    APPROVED_MATERIALIZATION_SPECS,
    materialize_experiment_workspace,
)
from experiments.csdei_v1.phase6C_revision2.registered_calibration_manager import create_calibration_record
from experiments.csdei_v1.phase6C_revision2.registered_checkpoint_selector import (
    create_checkpoint_selection_record,
)
from experiments.csdei_v1.phase6C_revision2.training_preflight_v2 import (
    RamOverrideAuthorization,
    SingleGPULock,
    run_training_preflight_v2,
)
from scripts.registry.calibration import compute_normal_quantile_threshold
from scripts.registry.canonical_registry import MVTEC_CATEGORIES, sha256_file
from scripts.registry.preprocessing import build_patchcore_transform, get_preprocessing_config


class DeprecatedExecutionPathError(RuntimeError):
    """Raised when an obsolete Revision 2 production execution path is called."""


def build_patchcore_v2_dry_run(
    experiment_key: str,
    *,
    ram_override: RamOverrideAuthorization | None = None,
) -> dict[str, Any]:
    allowlist_key = "PATCHCORE_A1" if experiment_key.upper() == "A1" else "PATCHCORE_A2"
    spec = APPROVED_MATERIALIZATION_SPECS[allowlist_key]
    cfg = yaml.safe_load((PROJECT_ROOT / spec.config_relpath).read_text(encoding="utf-8"))
    output_dir = PROJECT_ROOT / cfg["outputs"]["root_dir"]

    preflight = run_training_preflight_v2(
        allowlist_key=allowlist_key,
        output_dir=output_dir,
        workspace_dir=None,
        require_completed_workspace=False,
        seed=int(cfg["model"]["seed"]),
        ram_override=ram_override,
    )
    return {
        "mode": "DRY_RUN_VALIDATED_V2",
        "allowlist_key": allowlist_key,
        "experiment_id": spec.experiment_id,
        "protocol": spec.protocol,
        "config_sha256": spec.expected_config_sha256,
        "manifest_sha256": spec.expected_manifest_sha256,
        "batch_size": int(cfg["resources"]["train_batch_size"]),
        "num_workers": int(cfg["resources"]["num_workers"]),
        "scaler_policy": cfg["calibration"].get("scaler_policy", "NONE"),
        "calibration_enabled": bool(cfg["calibration"]["enabled"]),
        "preflight": preflight,
        "training_executed": False,
        "test_split_accessed": False,
    }


def run_patchcore_v2(
    experiment_key: str,
    *,
    execute: bool = False,
    ram_override: RamOverrideAuthorization | None = None,
) -> dict[str, Any]:
    if not execute:
        return build_patchcore_v2_dry_run(experiment_key, ram_override=ram_override)
    raise DeprecatedExecutionPathError(
        "DEPRECATED_EXECUTION_PATH: patchcore_training_runner_v2.run_patchcore_v2(execute=True) "
        "is permanently disabled because it bypasses Phase 6C Revision 3/4 controls. "
        "Use experiments/csdei_v1/phase6C_revision4/patchcore_a1_runner_v4.py or patchcore_a2_runner_v4.py."
    )

    # Historical Revision 2 execution code preserved below for reproducibility auditability:

    allowlist_key = "PATCHCORE_A1" if experiment_key.upper() == "A1" else "PATCHCORE_A2"
    spec = APPROVED_MATERIALIZATION_SPECS[allowlist_key]
    cfg = yaml.safe_load((PROJECT_ROOT / spec.config_relpath).read_text(encoding="utf-8"))
    output_dir = PROJECT_ROOT / cfg["outputs"]["root_dir"]
    workspace_dir = PROJECT_ROOT / spec.default_dest_relpath

    gpu_lock = SingleGPULock()
    gpu_lock.acquire(spec.experiment_id)
    try:
        if not workspace_dir.exists():
            materialize_experiment_workspace(allowlist_key, dest_root=workspace_dir)

        run_training_preflight_v2(
            allowlist_key=allowlist_key,
            output_dir=output_dir,
            workspace_dir=workspace_dir,
            require_completed_workspace=True,
            seed=int(cfg["model"]["seed"]),
            ram_override=ram_override,
            override_log_path=PROJECT_ROOT / "experiments/csdei_v1/phase6C_runs/ram_override_audit.jsonl",
        )
        output_dir.mkdir(parents=True, exist_ok=False)

        from anomalib.data import Folder
        from anomalib.engine import Engine
        from anomalib.models import Patchcore
        from PIL import Image

        prep_cfg = get_preprocessing_config(cfg["model"]["preprocessing_configuration_id"])
        prep_hash = hashlib.sha256(json.dumps(prep_cfg.to_dict(), sort_keys=True).encode("utf-8")).hexdigest()
        binary_hash = hashlib.sha256(b"binary_2class_normal_vs_anomaly").hexdigest()

        new_models: list[dict[str, Any]] = []
        new_thresholds: list[dict[str, Any]] = []

        for cat in sorted(MVTEC_CATEGORIES):
            cat_out = output_dir / cat
            cat_out.mkdir(parents=True, exist_ok=True)
            datamodule = Folder(
                name=f"phase6c_rev2_{experiment_key.lower()}_{cat}",
                normal_dir=workspace_dir / cat / "train" / "good",
                train_batch_size=int(cfg["resources"]["train_batch_size"]),
                eval_batch_size=int(cfg["resources"]["eval_batch_size"]),
                num_workers=0,
                test_split_mode="none",
                val_split_mode="none",
                seed=int(cfg["model"]["seed"]),
            )
            pre_processor = Patchcore.configure_pre_processor(
                image_size=(prep_cfg.resize_height, prep_cfg.resize_width),
                center_crop_size=prep_cfg.center_crop_size,
            )
            model = Patchcore(
                backbone=cfg["model"]["backbone"],
                layers=list(cfg["model"]["layers"]),
                coreset_sampling_ratio=float(cfg["model"]["coreset_sampling_ratio"]),
                num_neighbors=int(cfg["model"]["num_neighbors"]),
                pre_processor=pre_processor,
            )
            engine = Engine(accelerator="gpu", devices=1, default_root_dir=str(cat_out))
            engine.fit(model=model, datamodule=datamodule)

            ckpt_pt = cat_out / "model.pt"
            torch.save(
                {
                    "model_state_dict": model.model.state_dict(),
                    "backbone": cfg["model"]["backbone"],
                    "layers": list(cfg["model"]["layers"]),
                    "num_neighbors": int(cfg["model"]["num_neighbors"]),
                    "coreset_sampling_ratio": float(cfg["model"]["coreset_sampling_ratio"]),
                    "category": cat,
                    "memory_bank": model.model.memory_bank.cpu(),
                    "preprocessing_configuration": prep_cfg.config_id,
                    "protocol": spec.protocol,
                },
                ckpt_pt,
            )
            ckpt_sha = sha256_file(ckpt_pt)
            model_id = cfg["governance"]["registered_model_id_template"].format(category=cat)

            val_stub = cat_out / "train_summary.json"
            val_stub.write_text(json.dumps({"category": cat, "test_split_accessed": False}), encoding="utf-8")
            create_checkpoint_selection_record(
                output_path=cat_out / "checkpoint_selection_record.json",
                experiment_id=spec.experiment_id,
                split_protocol=spec.protocol,
                config_hash=spec.expected_config_sha256,
                model_id=model_id,
                checkpoint_path=ckpt_pt,
                training_manifest_hash=spec.expected_manifest_sha256,
                validation_manifest_hash=spec.expected_manifest_sha256,
                validation_result_path=val_stub,
                selection_split="train_only_a1" if allowlist_key == "PATCHCORE_A1" else "cal_val",
                selection_metric="memory_bank_deterministic_fit",
            )

            thresh_ref = {"path": None, "eligibility": "NONE"}
            if allowlist_key == "PATCHCORE_A2":
                cal_dir = workspace_dir / cat / "cal_val" / "good"
                transform = build_patchcore_transform(prep_cfg.config_id)
                model.to("cuda").eval()
                orig_pp = model.pre_processor
                model.pre_processor = None
                scores = []
                try:
                    with torch.no_grad():
                        for img_p in sorted(cal_dir.glob("*")):
                            pil = Image.open(img_p).convert("RGB")
                            scores.append(float(model(transform(pil).unsqueeze(0).to("cuda")).pred_score.item()))
                finally:
                    model.pre_processor = orig_pp
                dec = compute_normal_quantile_threshold(scores, alpha=0.05)
                thresh_dir = output_dir / "thresholds"
                thresh_dir.mkdir(parents=True, exist_ok=True)
                thresh_file = thresh_dir / f"{cat}_threshold.json"
                thresh_file.write_text(
                    json.dumps({"category": cat, "status": dec.status, "threshold": dec.threshold, "n_samples": dec.n_samples, "alpha": 0.05}, indent=2),
                    encoding="utf-8",
                )
                if dec.status == "CALIBRATED_NORMAL_ONLY" and dec.threshold is not None:
                    tid = cfg["governance"]["registered_threshold_id_template"].format(category=cat)
                    t_sha = sha256_file(thresh_file)
                    create_calibration_record(
                        output_path=thresh_dir / f"{cat}_calibration_record.json",
                        model_id=model_id,
                        checkpoint_sha256=ckpt_sha,
                        split_protocol=spec.protocol,
                        category=cat,
                        calibration_manifest_hash=spec.expected_manifest_sha256,
                        calibration_method="NORMAL_ONLY_ORDER_STATISTIC_CONFORMAL_QUANTILE",
                        alpha=0.05,
                        threshold=dec.threshold,
                        preprocessing_config_hash=prep_hash,
                        calibration_result_artifact_id=tid,
                        calibration_result_artifact_path=thresh_file,
                    )
                    new_thresholds.append(
                        {
                            "artifact_id": tid,
                            "artifact_path": thresh_file.relative_to(PROJECT_ROOT).as_posix(),
                            "artifact_sha256": t_sha,
                            "category": cat,
                            "model_id": model_id,
                            "split_protocol": spec.protocol,
                            "calibration_manifest_hash": spec.expected_manifest_sha256,
                            "calibration_method": "NORMAL_ONLY_ORDER_STATISTIC_CONFORMAL_QUANTILE",
                            "target_normal_false_reject_rate": 0.05,
                            "training_model_sha256": ckpt_sha,
                            "preprocessing_configuration": prep_cfg.config_id,
                            "creation_metadata": {"experiment_id": spec.experiment_id},
                        }
                    )
                    thresh_ref = {"path": thresh_file.relative_to(PROJECT_ROOT).as_posix(), "eligibility": "CALIBRATED_NORMAL_ONLY"}
                else:
                    thresh_ref = {"path": thresh_file.relative_to(PROJECT_ROOT).as_posix(), "eligibility": "NOT_CALIBRATABLE_AT_TARGET_ALPHA"}

            new_models.append(
                {
                    "model_id": model_id,
                    "model_family": "patchcore",
                    "architecture": "Patchcore(wide_resnet50_2; layers=[layer2,layer3])",
                    "model_version": "phase6c_rev2_v1",
                    "checkpoint_path": ckpt_pt.relative_to(PROJECT_ROOT).as_posix(),
                    "checkpoint_sha256": ckpt_sha,
                    "category": cat,
                    "num_classes": 2,
                    "dataset_id": f"phase6a_rev1:{allowlist_key.lower()}:{cat}",
                    "dataset_manifest_hash": spec.expected_manifest_sha256,
                    "split_protocol": spec.protocol,
                    "training_split": "train_normal",
                    "calibration_split": "cal_val_normal" if allowlist_key == "PATCHCORE_A2" else "NONE",
                    "evaluation_split": "official_test",
                    "training_seed": "42",
                    "input_resolution": "256x256",
                    "preprocessing_configuration": prep_cfg.config_id,
                    "class_mapping_hash": binary_hash,
                    "scaler_reference": {"path": None, "eligibility": "CLEAN_NONE"},
                    "threshold_reference": thresh_ref,
                    "calibration_method": "NONE" if allowlist_key == "PATCHCORE_A1" else "NORMAL_ONLY_ORDER_STATISTIC_CONFORMAL_QUANTILE",
                    "training_provenance": f"Trained cleanly under {spec.experiment_id}.",
                    "artifact_eligibility": "CLEAN_TRAINED_CHECKPOINT",
                    "creation_timestamp": datetime.now(timezone.utc).replace(microsecond=0).isoformat(),
                    "software_versions": {"torch": torch.__version__},
                }
            )
            del engine, model, datamodule
            gc.collect()
            torch.cuda.empty_cache()

        reg_path = PROJECT_ROOT / cfg["governance"]["canonical_registry_path"]
        atomic_register_artifacts(registry_path=reg_path, new_models=new_models, new_thresholds=new_thresholds)
        return {"status": "TRAINING_AND_REGISTRATION_COMPLETE", "registered_models": len(new_models), "registered_thresholds": len(new_thresholds)}
    finally:
        gpu_lock.release()


def main() -> int:
    parser = argparse.ArgumentParser(description="Phase 6C Revision 2 PatchCore Runner v2")
    parser.add_argument("--experiment", choices=["A1", "A2"], required=True)
    parser.add_argument("--dry-run", action="store_true", default=True)
    parser.add_argument("--validate-only", action="store_true")
    parser.add_argument("--override-ram-gb", type=float, default=None)
    parser.add_argument("--override-by", type=str, default="")
    parser.add_argument("--override-reason", type=str, default="")
    args = parser.parse_args()

    override = None
    if args.override_ram_gb is not None:
        override = RamOverrideAuthorization(
            authorized_by=args.override_by,
            reason=args.override_reason,
            approved_min_avail_ram_gb=args.override_ram_gb,
        )
    print(json.dumps(build_patchcore_v2_dry_run(args.experiment, ram_override=override), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
