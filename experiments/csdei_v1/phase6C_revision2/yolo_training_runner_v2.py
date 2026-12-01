"""Phase 6C Revision 2 — Governed YOLO11s Protocol B Training Runner v2.

Enforces:
- Fresh 73-class DetectionModel construction initialized from generic COCO yolo11s.pt backbone
  weights per seed (42, 123, 456), asserting model.nc == 73 immediately after construction AND
  after training.
- Prohibits V2, V3, V4, masks_v1, Roboflow checkpoints, and cross-seed initialization.
- Passes ALL locked hyperparameters explicitly (including multi_scale=False, imgsz=640,
  batch=4, nbs=64, workers=0, amp=True, cache=False, epochs=120, patience=30, close_mosaic=20).
- Evaluates only on cal_val during training/selection, creates registered selection record,
  and updates canonical registry atomically.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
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
from experiments.csdei_v1.phase6C_revision2.registered_checkpoint_selector import (
    create_checkpoint_selection_record,
)
from experiments.csdei_v1.phase6C_revision2.training_preflight_v2 import (
    RamOverrideAuthorization,
    SingleGPULock,
    run_training_preflight_v2,
)
from scripts.registry.calibration import RuntimeMode
from scripts.registry.canonical_registry import CanonicalModelRegistry, sha256_file


class YoloArchitectureAssertionError(RuntimeError):
    """Raised when constructed or trained YOLO class count / initializer checks fail."""


class DeprecatedExecutionPathError(RuntimeError):
    """Raised when an obsolete Revision 2 production execution path is called."""


def build_fresh_yolo11s_73_model(
    *,
    initializer_ckpt_path: Path,
    expected_initializer_sha256: str,
    names_73: list[str],
    seed: int,
) -> Any:
    """Construct a fresh 73-class YOLO11s model initialized from verified COCO backbone weights.

    Asserts 73-class head & YAML configuration IMMEDIATELY after construction.
    """
    if len(names_73) != 73:
        raise YoloArchitectureAssertionError(f"Expected 73 class names, got {len(names_73)}.")
    actual_sha = sha256_file(initializer_ckpt_path)
    if actual_sha != expected_initializer_sha256:
        raise YoloArchitectureAssertionError(
            f"COCO initializer SHA-256 mismatch: expected={expected_initializer_sha256}, actual={actual_sha}"
        )

    from ultralytics import YOLO
    from ultralytics.nn.tasks import DetectionModel

    torch.manual_seed(int(seed))
    dm73 = DetectionModel(cfg="yolo11s.yaml", ch=3, nc=73, verbose=False)
    ckpt = torch.load(str(initializer_ckpt_path), map_location="cpu", weights_only=False)
    src_sd = ckpt["model"].float().state_dict()
    dst_sd = dm73.state_dict()
    # Transfer only shape-compatible backbone/neck weights; 73-class Detect head stays freshly seeded!
    matched = {k: v for k, v in src_sd.items() if k in dst_sd and v.shape == dst_sd[k].shape}
    dm73.load_state_dict(matched, strict=False)
    dm73.names = {i: n for i, n in enumerate(names_73)}

    model = YOLO("yolo11s.yaml")
    model.model = dm73
    model.overrides["task"] = "detect"
    model.overrides["nc"] = 73

    # Immediate post-construction assertions (Section 9)
    if int(model.model.model[-1].nc) != 73 or int(model.model.yaml["nc"]) != 73 or len(model.names) != 73:
        raise YoloArchitectureAssertionError(
            f"Fresh YOLO11s 73-class assertion failed: head_nc={model.model.model[-1].nc}, "
            f"yaml_nc={model.model.yaml.get('nc')}, names={len(model.names)}"
        )
    return model


def build_explicit_train_kwargs(cfg: dict[str, Any], *, workspace_dir: Path, project_dir: Path, run_name: str, seed: int) -> dict[str, Any]:
    """Build complete explicit hyperparameter dict (relying on zero unrecorded Ultralytics defaults)."""
    t = cfg["training"]
    return {
        "data": str(workspace_dir / "data.yaml"),
        "epochs": int(t["epochs"]),
        "imgsz": int(t["imgsz"]),
        "multi_scale": bool(t["multi_scale"]),  # Must be False explicitly
        "batch": int(t["batch"]),
        "nbs": int(t["nbs"]),
        "workers": int(t["workers"]),  # 0
        "amp": bool(t["amp"]),
        "cache": bool(t["cache"]),  # False
        "patience": int(t["patience"]),
        "close_mosaic": int(t["close_mosaic"]),
        "lr0": float(t["lr0"]),
        "lrf": float(t["lrf"]),
        "cos_lr": bool(t["cos_lr"]),
        "warmup_epochs": int(t["warmup_epochs"]),
        "dropout": float(t["dropout"]),
        "weight_decay": float(t["weight_decay"]),
        "deterministic": bool(t["deterministic"]),
        "seed": int(seed),
        "device": int(cfg["resources"]["device"]),
        "project": str(project_dir),
        "name": run_name,
        "exist_ok": False,
        "save": True,
        "save_period": int(t["save_period"]),
        "plots": True,
        "val": True,
        "rect": False,
    }


def build_yolo_v2_dry_run(
    *,
    seed: int = 42,
    ram_override: RamOverrideAuthorization | None = None,
) -> dict[str, Any]:
    if seed not in {42, 123, 456}:
        raise ValueError(f"Unsupported seed {seed}; approved seeds=[42, 123, 456]")
    spec = APPROVED_MATERIALIZATION_SPECS["YOLO_PROTOCOL_B"]
    cfg = yaml.safe_load((PROJECT_ROOT / spec.config_relpath).read_text(encoding="utf-8"))
    project_dir = PROJECT_ROOT / cfg["outputs"]["project_dir"]
    run_name = cfg["outputs"]["run_name_template"].format(seed=seed)
    run_dir = project_dir / run_name
    workspace_dir = PROJECT_ROOT / spec.default_dest_relpath

    seed42_sel = project_dir / "yolo11s_proto_b_seed42" / "checkpoint_selection_record.json"
    preflight = run_training_preflight_v2(
        allowlist_key="YOLO_PROTOCOL_B",
        output_dir=run_dir,
        workspace_dir=None,
        require_completed_workspace=False,
        seed=seed,
        ram_override=ram_override,
        seed42_selection_record=seed42_sel if seed in (123, 456) else None,
    )
    explicit_kwargs = build_explicit_train_kwargs(
        cfg, workspace_dir=workspace_dir, project_dir=project_dir, run_name=run_name, seed=seed
    )
    if explicit_kwargs["multi_scale"] is not False:
        raise YoloArchitectureAssertionError("multi_scale must be explicitly False.")
    return {
        "mode": "DRY_RUN_VALIDATED_V2",
        "allowlist_key": "YOLO_PROTOCOL_B",
        "experiment_id": spec.experiment_id,
        "protocol": spec.protocol,
        "seed": seed,
        "independent_fresh_coco_init": True,
        "expected_nc": 73,
        "explicit_train_kwargs": explicit_kwargs,
        "preflight": preflight,
        "training_executed": False,
        "test_split_accessed": False,
    }


def run_yolo_v2(
    *,
    seed: int = 42,
    execute: bool = False,
    ram_override: RamOverrideAuthorization | None = None,
) -> dict[str, Any]:
    if not execute:
        return build_yolo_v2_dry_run(seed=seed, ram_override=ram_override)
    raise DeprecatedExecutionPathError(
        "DEPRECATED_EXECUTION_PATH: yolo_training_runner_v2.run_yolo_v2(execute=True) "
        "is permanently disabled because it bypasses Phase 6C Revision 3/4 controls. "
        "Use experiments/csdei_v1/phase6C_revision4/yolo_protocol_b_runner_v4.py."
    )

    # Historical Revision 2 execution code preserved below for reproducibility auditability:

    spec = APPROVED_MATERIALIZATION_SPECS["YOLO_PROTOCOL_B"]
    cfg = yaml.safe_load((PROJECT_ROOT / spec.config_relpath).read_text(encoding="utf-8"))
    project_dir = PROJECT_ROOT / cfg["outputs"]["project_dir"]
    run_name = cfg["outputs"]["run_name_template"].format(seed=seed)
    run_dir = project_dir / run_name
    workspace_dir = PROJECT_ROOT / spec.default_dest_relpath
    seed42_sel = project_dir / "yolo11s_proto_b_seed42" / "checkpoint_selection_record.json"

    yolo_cfg_dir = PROJECT_ROOT / cfg["outputs"]["yolo_config_dir"]
    yolo_cfg_dir.mkdir(parents=True, exist_ok=True)
    os.environ["YOLO_CONFIG_DIR"] = str(yolo_cfg_dir)

    gpu_lock = SingleGPULock()
    gpu_lock.acquire(f"{spec.experiment_id}:seed{seed}")
    try:
        if not workspace_dir.exists():
            materialize_experiment_workspace("YOLO_PROTOCOL_B", dest_root=workspace_dir)

        run_training_preflight_v2(
            allowlist_key="YOLO_PROTOCOL_B",
            output_dir=run_dir,
            workspace_dir=workspace_dir,
            require_completed_workspace=True,
            seed=seed,
            ram_override=ram_override,
            override_log_path=PROJECT_ROOT / "experiments/csdei_v1/phase6C_runs/ram_override_audit.jsonl",
            seed42_selection_record=seed42_sel if seed in (123, 456) else None,
            yolo_config_dir=yolo_cfg_dir,
        )

        reg_path = PROJECT_ROOT / cfg["governance"]["canonical_registry_path"]
        creg = CanonicalModelRegistry(reg_path, mode=RuntimeMode.CLEAN_RESEARCH)
        init_path = creg.resolve_checkpoint(
            cfg["initialization"]["primary_initializer_id"],
            split_protocol=spec.protocol,
            expected_model_family="yolo",
            use_case="generic_pretrained_initializer",
        )
        names_73 = list(yaml.safe_load((PROJECT_ROOT / str(spec.expected_class_mapping_relpath)).read_text(encoding="utf-8"))["names"])
        model = build_fresh_yolo11s_73_model(
            initializer_ckpt_path=init_path,
            expected_initializer_sha256=cfg["initialization"]["primary_initializer_sha256"],
            names_73=names_73,
            seed=seed,
        )

        train_kwargs = build_explicit_train_kwargs(
            cfg, workspace_dir=workspace_dir, project_dir=project_dir, run_name=run_name, seed=seed
        )
        model.train(**train_kwargs)

        best_pt = run_dir / "weights" / "best.pt"
        from ultralytics import YOLO

        final_model = YOLO(str(best_pt))
        if int(final_model.model.model[-1].nc) != 73 or len(final_model.names) != 73:
            raise YoloArchitectureAssertionError("Final trained YOLO best.pt lost 73-class invariant!")

        val_res = final_model.val(
            data=str(workspace_dir / "data.yaml"),
            split="val",
            imgsz=int(cfg["evaluation"]["eval_imgsz"]),
            conf=float(cfg["evaluation"]["eval_conf"]),
            iou=float(cfg["evaluation"]["eval_iou"]),
            rect=bool(cfg["evaluation"]["eval_rect"]),
            augment=bool(cfg["evaluation"]["eval_augment"]),
        )
        val_summary_path = run_dir / "cal_val_validation_summary.json"
        val_summary_path.write_text(
            json.dumps(
                {
                    "seed": seed,
                    "selection_split": "cal_val",
                    "cal_val_map50": float(val_res.box.map50),
                    "cal_val_map50_95": float(val_res.box.map),
                    "test_split_accessed": False,
                },
                indent=2,
            ),
            encoding="utf-8",
        )

        model_id = cfg["governance"]["registered_model_id_template"].format(seed=seed)
        create_checkpoint_selection_record(
            output_path=run_dir / "checkpoint_selection_record.json",
            experiment_id=spec.experiment_id,
            split_protocol=spec.protocol,
            config_hash=spec.expected_config_sha256,
            model_id=model_id,
            checkpoint_path=best_pt,
            training_manifest_hash=spec.expected_manifest_sha256,
            validation_manifest_hash=spec.expected_manifest_sha256,
            validation_result_path=val_summary_path,
            selection_split="cal_val",
            selection_metric="cal_val_map50_95",
            selection_value=float(val_res.box.map),
        )
        atomic_register_artifacts(
            registry_path=reg_path,
            new_models=[
                {
                    "model_id": model_id,
                    "model_family": "yolo",
                    "architecture": "YOLO11s",
                    "model_version": f"phase6c_rev2_seed{seed}",
                    "checkpoint_path": best_pt.relative_to(PROJECT_ROOT).as_posix(),
                    "checkpoint_sha256": sha256_file(best_pt),
                    "category": "mvtec_73",
                    "num_classes": 73,
                    "dataset_id": "phase6a_rev1:protocol_b",
                    "dataset_manifest_hash": spec.expected_manifest_sha256,
                    "split_protocol": spec.protocol,
                    "training_split": "train",
                    "calibration_split": "cal_val",
                    "evaluation_split": "test",
                    "training_seed": str(seed),
                    "input_resolution": "640x640",
                    "preprocessing_configuration": "yolo_ultralytics_letterbox",
                    "class_mapping_hash": spec.expected_class_mapping_sha256,
                    "scaler_reference": {"path": None, "eligibility": "N/A"},
                    "threshold_reference": {"path": None, "eligibility": "N/A"},
                    "calibration_method": "cal_val_best_pt_selection",
                    "training_provenance": f"Trained from fresh COCO yolo11s.pt under seed={seed}.",
                    "artifact_eligibility": "CLEAN_TRAINED_CHECKPOINT",
                    "creation_timestamp": datetime.now(timezone.utc).replace(microsecond=0).isoformat(),
                    "software_versions": {"torch": torch.__version__},
                }
            ],
        )
        return {"status": "TRAINING_AND_REGISTRATION_COMPLETE", "model_id": model_id}
    finally:
        gpu_lock.release()


def main() -> int:
    parser = argparse.ArgumentParser(description="Phase 6C Revision 2 YOLO Training Runner v2")
    parser.add_argument("--seed", type=int, default=42, choices=[42, 123, 456])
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
    print(json.dumps(build_yolo_v2_dry_run(seed=args.seed, ram_override=override), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
