"""Phase 6C Revision 1 — Governed YOLO11s Protocol B Training Runner.

Supports --dry-run (default) and --validate-only without launching training.
Real execution enforces:
- Pre-flight config, manifest, registry, resource, and test-exclusion checks
- Fresh generic COCO yolo11s.pt initializer + fresh 73-class head per seed
- Single-GPU lock, workers=0, cache=False, amp=True, imgsz=640, batch=4, nbs=64
- Seed 123 and 456 blocked until seed 42 completes & passes cal_val validation
- Zero access to final test split (484 images) during training or model selection
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from experiments.csdei_v1.phase6C_revision1.non_destructive_materializer import (
    materialize_yolo_protocol_b,
)
from experiments.csdei_v1.phase6C_revision1.sealed_test_evaluation_gate import (
    assert_no_test_paths_in_training_workspace,
)
from experiments.csdei_v1.phase6C_revision1.training_preflight import (
    APPROVED_EXPERIMENTS,
    PreflightError,
    SingleGPULock,
    run_training_preflight,
)
from scripts.registry.calibration import RuntimeMode
from scripts.registry.canonical_registry import CanonicalModelRegistry, sha256_file

EXPERIMENT_ID = "phase6c_yolo11s_protocol_b_clean_v1"


def build_yolo_dry_run_plan(seed: int = 42) -> dict[str, Any]:
    if seed not in {42, 123, 456}:
        raise PreflightError(f"Unsupported YOLO seed {seed}; approved seeds are [42, 123, 456].")
    cfg_path = APPROVED_EXPERIMENTS[EXPERIMENT_ID]
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    project_dir = PROJECT_ROOT / cfg["outputs"]["project_dir"]
    run_name = cfg["outputs"]["run_name_template"].format(seed=seed)
    run_dir = project_dir / run_name
    workspace_dir = PROJECT_ROOT / cfg["dataset"]["materialized_train_workspace"]
    seed42_val_report = project_dir / "yolo11s_proto_b_seed42" / "cal_val_validation_summary.json"
    yolo_cfg_dir = PROJECT_ROOT / cfg["outputs"]["yolo_config_dir"]

    preflight = run_training_preflight(
        experiment_id=EXPERIMENT_ID,
        output_dir=run_dir,
        workspace_dir=None,
        seed=seed,
        seed42_validation_report=seed42_val_report if seed in (123, 456) else None,
        yolo_config_dir=None,
    )

    creg = CanonicalModelRegistry(
        PROJECT_ROOT / cfg["governance"]["canonical_registry_path"],
        mode=RuntimeMode.CLEAN_RESEARCH,
    )
    init_path = creg.resolve_checkpoint(
        cfg["initialization"]["primary_initializer_id"],
        split_protocol=cfg["governance"]["split_protocol"],
        expected_model_family="yolo",
        use_case="generic_pretrained_initializer",
    )

    return {
        "mode": "DRY_RUN_VALIDATED",
        "experiment_id": EXPERIMENT_ID,
        "protocol": cfg["governance"]["split_protocol"],
        "seed": seed,
        "config_path": str(cfg_path),
        "config_sha256": sha256_file(cfg_path),
        "initializer_id": cfg["initialization"]["primary_initializer_id"],
        "initializer_path": str(init_path),
        "initializer_sha256": sha256_file(init_path),
        "independent_fresh_head_73": True,
        "workspace_dir": str(workspace_dir),
        "output_run_dir": str(run_dir),
        "hyperparameters": {
            "imgsz": cfg["training"]["imgsz"],
            "batch": cfg["training"]["batch"],
            "nbs": cfg["training"]["nbs"],
            "workers": cfg["training"]["workers"],
            "amp": cfg["training"]["amp"],
            "cache": cfg["training"]["cache"],
            "epochs": cfg["training"]["epochs"],
            "patience": cfg["training"]["patience"],
            "close_mosaic": cfg["training"]["close_mosaic"],
            "deterministic": cfg["training"]["deterministic"],
        },
        "checkpoint_selection_split": "cal_val",
        "preflight": preflight,
        "training_executed": False,
        "test_split_accessed": False,
    }


def run_yolo_experiment(*, seed: int = 42, execute: bool = False) -> dict[str, Any]:
    plan = build_yolo_dry_run_plan(seed=seed)
    if not execute:
        return plan

    cfg = yaml.safe_load(Path(plan["config_path"]).read_text(encoding="utf-8"))
    workspace_dir = Path(plan["workspace_dir"])
    run_dir = Path(plan["output_run_dir"])
    project_dir = run_dir.parent
    seed42_val_report = project_dir / "yolo11s_proto_b_seed42" / "cal_val_validation_summary.json"
    yolo_cfg_dir = PROJECT_ROOT / cfg["outputs"]["yolo_config_dir"]
    yolo_cfg_dir.mkdir(parents=True, exist_ok=True)
    os.environ["YOLO_CONFIG_DIR"] = str(yolo_cfg_dir)

    gpu_lock = SingleGPULock()
    gpu_lock.acquire(holder_id=f"{EXPERIMENT_ID}:seed{seed}")
    try:
        if not workspace_dir.exists():
            materialize_yolo_protocol_b(
                dest_root=workspace_dir,
                manifest_path=PROJECT_ROOT / cfg["dataset"]["manifest_path"],
                expected_manifest_sha256=cfg["dataset"]["manifest_sha256"],
                class_mapping_yaml=PROJECT_ROOT / cfg["dataset"]["class_mapping_yaml"],
                expected_class_mapping_sha256=cfg["dataset"]["class_mapping_sha256"],
            )
        assert_no_test_paths_in_training_workspace(
            workspace_dir=workspace_dir,
            manifest_path=PROJECT_ROOT / cfg["dataset"]["manifest_path"],
            data_yaml_path=workspace_dir / "data.yaml",
        )
        run_training_preflight(
            experiment_id=EXPERIMENT_ID,
            output_dir=run_dir,
            workspace_dir=workspace_dir,
            seed=seed,
            seed42_validation_report=seed42_val_report if seed in (123, 456) else None,
            yolo_config_dir=yolo_cfg_dir,
        )

        from ultralytics import YOLO

        # Fresh initialization per seed from verified generic COCO yolo11s.pt (NEVER from seed 42 checkpoint)
        model = YOLO(plan["initializer_path"])
        model.train(
            data=str(workspace_dir / "data.yaml"),
            epochs=int(cfg["training"]["epochs"]),
            imgsz=int(cfg["training"]["imgsz"]),
            batch=int(cfg["training"]["batch"]),
            nbs=int(cfg["training"]["nbs"]),
            workers=0,
            amp=bool(cfg["training"]["amp"]),
            cache=False,
            patience=int(cfg["training"]["patience"]),
            close_mosaic=int(cfg["training"]["close_mosaic"]),
            lr0=float(cfg["training"]["lr0"]),
            lrf=float(cfg["training"]["lrf"]),
            cos_lr=bool(cfg["training"]["cos_lr"]),
            warmup_epochs=int(cfg["training"]["warmup_epochs"]),
            dropout=float(cfg["training"]["dropout"]),
            weight_decay=float(cfg["training"]["weight_decay"]),
            deterministic=True,
            seed=int(seed),
            device=0,
            project=str(project_dir),
            name=run_dir.name,
            exist_ok=False,
            save=True,
            save_period=int(cfg["training"]["save_period"]),
            plots=True,
        )

        best_pt = run_dir / "weights" / "best.pt"
        val_model = YOLO(str(best_pt))
        val_metrics = val_model.val(
            data=str(workspace_dir / "data.yaml"),
            split="val",
            imgsz=int(cfg["evaluation"]["eval_imgsz"]),
            conf=float(cfg["evaluation"]["eval_conf"]),
            iou=float(cfg["evaluation"]["eval_iou"]),
            rect=bool(cfg["evaluation"]["eval_rect"]),
            augment=bool(cfg["evaluation"]["eval_augment"]),
        )
        summary = {
            "status": "VALIDATED_CAL_VAL_ONLY",
            "seed": seed,
            "best_pt_path": str(best_pt),
            "best_pt_sha256": sha256_file(best_pt),
            "selection_split": "cal_val",
            "cal_val_map50": float(val_metrics.box.map50),
            "cal_val_map50_95": float(val_metrics.box.map),
            "test_split_accessed": False,
        }
        (run_dir / "cal_val_validation_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        return summary
    finally:
        gpu_lock.release()


def main() -> int:
    parser = argparse.ArgumentParser(description="Phase 6C Revision 1 YOLO Protocol B Runner")
    parser.add_argument("--seed", type=int, default=42, choices=[42, 123, 456])
    mode_grp = parser.add_mutually_exclusive_group()
    mode_grp.add_argument("--dry-run", action="store_true", default=True)
    mode_grp.add_argument("--validate-only", action="store_true")
    mode_grp.add_argument("--execute", action="store_true", help="Launch real GPU training (requires pre-approval)")
    args = parser.parse_args()

    result = run_yolo_experiment(seed=args.seed, execute=bool(args.execute))
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
