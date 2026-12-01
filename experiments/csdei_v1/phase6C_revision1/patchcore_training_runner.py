"""Phase 6C Revision 1 — Governed PatchCore Training & Calibration Runner.

Supports --dry-run (default) and --validate-only without launching training or
touching disk. Real training execution requires explicit --execute and passes
all fail-closed preflight, materialization, VRAM, and calibration checks first.
"""

from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from pathlib import Path
from typing import Any

import torch
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from experiments.csdei_v1.phase6C_revision1.non_destructive_materializer import (
    materialize_patchcore_train_cal,
)
from experiments.csdei_v1.phase6C_revision1.training_preflight import (
    APPROVED_EXPERIMENTS,
    SingleGPULock,
    run_training_preflight,
)
from scripts.registry.calibration import compute_normal_quantile_threshold
from scripts.registry.canonical_registry import MVTEC_CATEGORIES, sha256_file
from scripts.registry.preprocessing import build_patchcore_transform, get_preprocessing_config


def build_execution_plan(experiment_key: str) -> dict[str, Any]:
    exp_id = (
        "phase6c_patchcore_a1_mvtec_ref_v1"
        if experiment_key.upper() == "A1"
        else "phase6c_patchcore_a2_normal_cal_v1"
    )
    cfg_path = APPROVED_EXPERIMENTS[exp_id]
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    prep_cfg = get_preprocessing_config(cfg["model"]["preprocessing_configuration_id"])
    output_dir = PROJECT_ROOT / cfg["outputs"]["root_dir"]
    workspace_dir = PROJECT_ROOT / cfg["dataset"]["materialized_train_workspace"]

    preflight = run_training_preflight(
        experiment_id=exp_id,
        output_dir=output_dir,
        workspace_dir=None,
        seed=int(cfg["model"]["seed"]),
    )
    return {
        "mode": "DRY_RUN_VALIDATED",
        "experiment_id": exp_id,
        "protocol": cfg["governance"]["split_protocol"],
        "config_path": str(cfg_path),
        "config_sha256": sha256_file(cfg_path),
        "workspace_dir": str(workspace_dir),
        "output_dir": str(output_dir),
        "batch_size": int(cfg["resources"]["train_batch_size"]),
        "num_workers": int(cfg["resources"]["num_workers"]),
        "sequential_categories": sorted(MVTEC_CATEGORIES),
        "preprocessing_configuration_id": prep_cfg.config_id,
        "calibration_enabled": bool(cfg["calibration"]["enabled"]),
        "scaler_policy": cfg["calibration"].get("scaler_policy", "NONE"),
        "preflight": preflight,
        "training_executed": False,
        "test_split_accessed": False,
    }


def run_patchcore_experiment(experiment_key: str, *, execute: bool = False) -> dict[str, Any]:
    """Run dry-run validation (default) or governed sequential PatchCore execution."""
    plan = build_execution_plan(experiment_key)
    if not execute:
        return plan

    cfg = yaml.safe_load(Path(plan["config_path"]).read_text(encoding="utf-8"))
    exp_id = plan["experiment_id"]
    protocol = plan["protocol"]
    output_dir = Path(plan["output_dir"])
    workspace_dir = Path(plan["workspace_dir"])

    gpu_lock = SingleGPULock()
    gpu_lock.acquire(holder_id=exp_id)
    try:
        manifest_path = PROJECT_ROOT / cfg["dataset"]["manifest_path"]
        materialize_patchcore_train_cal(
            protocol_id=protocol,
            dest_root=workspace_dir,
            manifest_path=manifest_path,
            expected_manifest_sha256=cfg["dataset"]["manifest_sha256"],
        )
        run_training_preflight(
            experiment_id=exp_id,
            output_dir=output_dir,
            workspace_dir=workspace_dir,
            seed=int(cfg["model"]["seed"]),
        )
        output_dir.mkdir(parents=True, exist_ok=False)

        from anomalib.data import Folder
        from anomalib.engine import Engine
        from anomalib.models import Patchcore

        prep_cfg = get_preprocessing_config(cfg["model"]["preprocessing_configuration_id"])
        state_path = output_dir / "run_state.json"
        state: dict[str, Any] = {
            "experiment_id": exp_id,
            "protocol": protocol,
            "completed_categories": {},
            "in_progress_category": None,
        }
        state_path.write_text(json.dumps(state, indent=2), encoding="utf-8")

        for cat in sorted(MVTEC_CATEGORIES):
            state["in_progress_category"] = cat
            state_path.write_text(json.dumps(state, indent=2), encoding="utf-8")
            cat_out = output_dir / cat
            cat_out.mkdir(parents=True, exist_ok=True)

            datamodule = Folder(
                name=f"phase6c_{experiment_key.lower()}_{cat}",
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
            engine = Engine(
                accelerator="gpu",
                devices=1,
                default_root_dir=str(cat_out),
            )
            t0 = time.time()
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
                    "protocol": protocol,
                },
                ckpt_pt,
            )
            cal_info: dict[str, Any] = {"status": "NO_CALIBRATION_A1"}
            if experiment_key.upper() == "A2":
                from PIL import Image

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
                            t = transform(pil).unsqueeze(0).to("cuda")
                            out = model(t)
                            scores.append(float(out.pred_score.item()))
                finally:
                    model.pre_processor = orig_pp
                decision = compute_normal_quantile_threshold(scores, alpha=0.05)
                thresh_dir = output_dir / "thresholds"
                thresh_dir.mkdir(parents=True, exist_ok=True)
                thresh_file = thresh_dir / f"{cat}_threshold.json"
                thresh_file.write_text(
                    json.dumps(
                        {
                            "category": cat,
                            "status": decision.status,
                            "threshold": decision.threshold,
                            "n_samples": decision.n_samples,
                            "order_statistic_k": decision.order_statistic_k,
                            "alpha": decision.alpha,
                            "metric_name": decision.metric_name,
                            "comparison_rule": decision.comparison_rule,
                            "training_model_sha256": sha256_file(ckpt_pt),
                            "protocol": protocol,
                        },
                        indent=2,
                    ),
                    encoding="utf-8",
                )
                cal_info = {"status": decision.status, "threshold_path": str(thresh_file)}

            # Explicit GPU memory eviction before next category
            del engine, model, datamodule
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

            state["completed_categories"][cat] = {
                "checkpoint_path": str(ckpt_pt),
                "checkpoint_sha256": sha256_file(ckpt_pt),
                "elapsed_s": round(time.time() - t0, 2),
                "calibration": cal_info,
            }
            state["in_progress_category"] = None
            state_path.write_text(json.dumps(state, indent=2), encoding="utf-8")

        return {"status": "TRAINING_COMPLETE_NO_TEST_EVAL_YET", **state}
    finally:
        gpu_lock.release()


def main() -> int:
    parser = argparse.ArgumentParser(description="Phase 6C Revision 1 PatchCore Runner")
    parser.add_argument("--experiment", choices=["A1", "A2"], required=True)
    mode_grp = parser.add_mutually_exclusive_group()
    mode_grp.add_argument("--dry-run", action="store_true", default=True)
    mode_grp.add_argument("--validate-only", action="store_true")
    mode_grp.add_argument("--execute", action="store_true", help="Launch real GPU training (requires pre-approval)")
    args = parser.parse_args()

    result = run_patchcore_experiment(args.experiment, execute=bool(args.execute))
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
