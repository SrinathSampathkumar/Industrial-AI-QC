"""Phase 6C Revision 4 — Hardened YOLO11s Protocol B Execution Runner.

Integrates ALL Revision 3 hardened controls in mandatory execution order (A -> J):
  - 3,656 training images, 1,214 cal_val images, 484 protected test images.
  - Fresh generic COCO yolo11s.pt initializer resolved via immutable Phase 6B registry.
  - Fresh 73-class DetectionModel head (assert model.nc == 73 before & after training).
  - imgsz=640, batch=4, nbs=64, workers=0, cache=False, amp=True, multi_scale=False.
  - Seed 42 primary; seeds 123 & 456 blocked unless all 12 seed-42 artifacts &
    explicit HumanReplicationApproval verify via seed_replication_gate.
  - Checkpoint selection strictly from actual cal_val validation results registered in
    AppendOnlyRunRegistry (zero test split access).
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

from experiments.csdei_v1.phase6C_revision2.non_destructive_materializer_v2 import (
    APPROVED_MATERIALIZATION_SPECS,
    EXPECTED_LOCK_MANIFEST_SHA256,
)
from experiments.csdei_v1.phase6C_revision3.append_run_registry import AppendOnlyRunRegistry
from experiments.csdei_v1.phase6C_revision3.checkpoint_selection_evidence import (
    create_and_register_selection_record,
)
from experiments.csdei_v1.phase6C_revision3.hardened_materializer import materialize_hardened_dataset
from experiments.csdei_v1.phase6C_revision3.hardened_training_preflight import (
    DEFAULT_GPU_LOCK_PATH,
    PreflightV2Limits,
    SingleGPULock,
    get_system_ram_gb,
    run_hardened_training_preflight,
)
from experiments.csdei_v1.phase6C_revision3.immutable_baseline_registry import (
    PINNED_BASELINE_REGISTRY_SHA256,
    load_immutable_baseline_registry,
    verify_baseline_registry_intact,
)
from experiments.csdei_v1.phase6C_revision3.seed_replication_gate import (
    HumanReplicationApproval,
    verify_seed42_for_replication,
)
from experiments.csdei_v1.phase6C_revision3.workspace_integrity_verifier import verify_workspace_full
from experiments.csdei_v1.phase6C_revision4.approved_manifest_schema_adapter import adapt_approved_manifest
from scripts.registry.calibration import validate_finite_number
from scripts.registry.canonical_registry import sha256_file

ALLOWLIST_KEY = "YOLO_PROTOCOL_B"
APPROVED_SEEDS = frozenset({42, 123, 456})


class YoloProtocolBRunnerError(RuntimeError):
    """Raised when Revision 4 YOLO Protocol B invariants, architecture checks, or gates fail."""


def _verify_locked_config_and_lockfile(project_root: Path) -> tuple[dict[str, Any], str]:
    spec = APPROVED_MATERIALIZATION_SPECS[ALLOWLIST_KEY]
    lock_p = (
        project_root
        / "experiments/csdei_v1/phase6C_revision1/final_approved_experiment_configs/config_lock_manifest.json"
    )
    if not lock_p.is_file() or sha256_file(lock_p) != EXPECTED_LOCK_MANIFEST_SHA256:
        raise YoloProtocolBRunnerError(f"config_lock_manifest.json SHA-256 failed: {lock_p}")
    cfg_p = project_root / spec.config_relpath
    if not cfg_p.is_file() or sha256_file(cfg_p) != spec.expected_config_sha256:
        raise YoloProtocolBRunnerError(f"Locked YOLO Protocol B config SHA-256 failed: {cfg_p}")
    cfg = yaml.safe_load(cfg_p.read_text(encoding="utf-8"))
    tr = cfg["training"]
    if (
        int(tr["imgsz"]) != 640
        or int(tr["batch"]) != 4
        or int(tr["nbs"]) != 64
        or int(tr["workers"]) != 0
        or tr["cache"] is not False
        or tr["amp"] is not True
        or tr["multi_scale"] is not False
    ):
        raise YoloProtocolBRunnerError("Locked YOLO Protocol B hyperparameters violated.")
    return cfg, sha256_file(cfg_p)


def build_fresh_yolo11s_73_model_v4(
    *,
    initializer_ckpt_path: Path,
    expected_initializer_sha256: str,
    names_73: list[str],
    seed: int,
) -> Any:
    """Construct fresh 73-class DetectionModel from generic COCO yolo11s.pt with immediate nc==73 assert."""
    if len(names_73) != 73:
        raise YoloProtocolBRunnerError(f"Expected 73 class names, got {len(names_73)}.")
    actual_sha = sha256_file(initializer_ckpt_path)
    if actual_sha != expected_initializer_sha256:
        raise YoloProtocolBRunnerError(
            f"COCO initializer SHA-256 mismatch: expected={expected_initializer_sha256}, actual={actual_sha}"
        )

    from ultralytics import YOLO
    from ultralytics.nn.tasks import DetectionModel

    torch.manual_seed(int(seed))
    dm73 = DetectionModel(cfg="yolo11s.yaml", ch=3, nc=73, verbose=False)
    ckpt = torch.load(str(initializer_ckpt_path), map_location="cpu", weights_only=False)
    src_sd = ckpt["model"].float().state_dict()
    dst_sd = dm73.state_dict()
    matched = {k: v for k, v in src_sd.items() if k in dst_sd and v.shape == dst_sd[k].shape}
    dm73.load_state_dict(matched, strict=False)
    dm73.names = {i: n for i, n in enumerate(names_73)}

    model = YOLO("yolo11s.yaml")
    model.model = dm73
    model.overrides["task"] = "detect"
    model.overrides["nc"] = 73

    assert int(model.model.model[-1].nc) == 73, "YOLO head nc != 73"
    assert int(model.model.yaml["nc"]) == 73, "YOLO model.yaml nc != 73"
    assert len(model.names) == 73, "YOLO model names length != 73"
    return model


def build_yolo_explicit_kwargs_v4(
    cfg: dict[str, Any], *, workspace_dir: Path, project_dir: Path, run_name: str, seed: int
) -> dict[str, Any]:
    t = cfg["training"]
    return {
        "data": str(workspace_dir / "data.yaml"),
        "epochs": int(t["epochs"]),
        "imgsz": 640,
        "multi_scale": False,
        "batch": 4,
        "nbs": 64,
        "workers": 0,
        "amp": True,
        "cache": False,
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


def build_yolo_protocol_b_dry_run_v4(
    *,
    seed: int = 42,
    project_root: Path = PROJECT_ROOT,
) -> dict[str, Any]:
    if seed not in APPROVED_SEEDS:
        raise YoloProtocolBRunnerError(f"Unsupported seed={seed}; allowed={sorted(APPROVED_SEEDS)}")

    spec = APPROVED_MATERIALIZATION_SPECS[ALLOWLIST_KEY]
    baseline_sha = verify_baseline_registry_intact()
    creg = load_immutable_baseline_registry(project_root=project_root)
    cfg, cfg_sha = _verify_locked_config_and_lockfile(project_root)
    manifest_summary, _ = adapt_approved_manifest(ALLOWLIST_KEY, project_root=project_root)

    init_path = creg.resolve_checkpoint(
        cfg["initialization"]["primary_initializer_id"],
        split_protocol=spec.protocol,
        expected_model_family="yolo",
        use_case="generic_pretrained_initializer",
    )
    if sha256_file(init_path) != cfg["initialization"]["primary_initializer_sha256"]:
        raise YoloProtocolBRunnerError("COCO yolo11s.pt initializer SHA-256 mismatch.")

    project_dir = (project_root / cfg["outputs"]["project_dir"]).resolve()
    run_name = cfg["outputs"]["run_name_template"].format(seed=seed)
    workspace_dir = (project_root / spec.default_dest_relpath).resolve()
    explicit_kwargs = build_yolo_explicit_kwargs_v4(
        cfg, workspace_dir=workspace_dir, project_dir=project_dir, run_name=run_name, seed=seed
    )

    avail_ram_gb, total_ram_gb = get_system_ram_gb()
    ram_gate_passed = avail_ram_gb >= PreflightV2Limits().min_avail_ram_gb

    return {
        "runner": "yolo_protocol_b_runner_v4",
        "mode": "DRY_RUN_ONLY",
        "allowlist_key": ALLOWLIST_KEY,
        "experiment_id": spec.experiment_id,
        "protocol": spec.protocol,
        "seed": seed,
        "baseline_registry_sha256": baseline_sha,
        "baseline_registry_pinned_sha256": PINNED_BASELINE_REGISTRY_SHA256,
        "locked_config_sha256": cfg_sha,
        "coco_initializer_path": init_path.relative_to(project_root).as_posix(),
        "coco_initializer_sha256": cfg["initialization"]["primary_initializer_sha256"],
        "expected_nc": 73,
        "manifest_schema_adapter": manifest_summary.to_dict(),
        "expected_train_images": 3656,
        "expected_cal_val_images": 1214,
        "expected_test_excluded": 484,
        "explicit_train_kwargs": explicit_kwargs,
        "seed_replication_gate_required": seed in (123, 456),
        "ram_gate": {
            "required_min_avail_ram_gb": PreflightV2Limits().min_avail_ram_gb,
            "measured_avail_ram_gb": round(avail_ram_gb, 2),
            "measured_total_ram_gb": round(total_ram_gb, 2),
            "ram_override_permitted": False,
            "passed": ram_gate_passed,
            "status": "PASS" if ram_gate_passed else "BLOCKED_BELOW_4GB_RAM_THRESHOLD",
        },
        "training_executed": False,
        "dataset_materialized": False,
        "test_gate_opened": False,
    }


def run_yolo_protocol_b_v4(
    *,
    seed: int = 42,
    execute: bool = False,
    human_replication_approval: HumanReplicationApproval | None = None,
    project_root: Path = PROJECT_ROOT,
    gpu_lock_path: Path = DEFAULT_GPU_LOCK_PATH,
) -> dict[str, Any]:
    """Authoritative YOLO11s Protocol B entry point enforcing Revision 3 controls A -> J."""
    if not execute:
        return build_yolo_protocol_b_dry_run_v4(seed=seed, project_root=project_root)

    if seed not in APPROVED_SEEDS:
        raise YoloProtocolBRunnerError(f"Unsupported seed={seed}; allowed={sorted(APPROVED_SEEDS)}")

    spec = APPROVED_MATERIALIZATION_SPECS[ALLOWLIST_KEY]
    # A. Immutable Phase 6B baseline registry verification
    baseline_sha = verify_baseline_registry_intact()
    creg = load_immutable_baseline_registry(project_root=project_root)

    # B. Locked config verification
    cfg, cfg_sha = _verify_locked_config_and_lockfile(project_root)

    # C. Schema-validated manifest resolution via allowlist
    adapt_approved_manifest(ALLOWLIST_KEY, project_root=project_root)

    project_dir = (project_root / cfg["outputs"]["project_dir"]).resolve()
    run_name = cfg["outputs"]["run_name_template"].format(seed=seed)
    run_dir = project_dir / run_name
    workspace_dir = (project_root / spec.default_dest_relpath).resolve()
    run_reg_dir = project_dir.parent / "run_registries"

    yolo_cfg_dir = (project_root / cfg["outputs"]["yolo_config_dir"]).resolve()
    yolo_cfg_dir.mkdir(parents=True, exist_ok=True)
    os.environ["YOLO_CONFIG_DIR"] = str(yolo_cfg_dir)

    # E. Materialize via hardened Rev 3 materializer
    if not workspace_dir.exists():
        materialize_hardened_dataset(ALLOWLIST_KEY, dest_root=workspace_dir, project_root=project_root)

    # F. Full disk re-scan & SHA-256 verification
    verify_workspace_full(allowlist_key=ALLOWLIST_KEY, workspace_dir=workspace_dir)

    # G. Acquire GPU lock
    gpu_lock = SingleGPULock(gpu_lock_path)
    gpu_lock.acquire(f"{spec.experiment_id}:seed{seed}")
    try:
        # H. Per-experiment AppendOnlyRunRegistry (isolated per seed or shared experiment run registry)
        seed42_reg_path = run_reg_dir / f"{spec.experiment_id}_seed42_run_registry.json"
        active_reg_path = run_reg_dir / f"{spec.experiment_id}_seed{seed}_run_registry.json"
        run_reg = AppendOnlyRunRegistry(
            registry_path=active_reg_path,
            experiment_id=spec.experiment_id,
            split_protocol=spec.protocol,
            parent_baseline_registry_hash=baseline_sha,
            experiment_config_hash=cfg_sha,
            project_root=project_root,
        )
        run_reg.verify_and_load()

        seed42_reg = None
        seed42_sel_p = None
        if seed in (123, 456):
            seed42_reg = AppendOnlyRunRegistry(
                registry_path=seed42_reg_path,
                experiment_id=spec.experiment_id,
                split_protocol=spec.protocol,
                parent_baseline_registry_hash=baseline_sha,
                experiment_config_hash=cfg_sha,
                project_root=project_root,
            )
            seed42_sel_p = project_dir / "yolo11s_proto_b_seed42" / "checkpoint_selection_record.json"
            verify_seed42_for_replication(
                target_seed=seed,
                allowlist_key=ALLOWLIST_KEY,
                seed42_run_registry=seed42_reg,
                seed42_selection_record_path=seed42_sel_p,
                human_approval=human_replication_approval,
                project_root=project_root,
            )

        # D. Hardened training preflight (mandatory >= 4.0 GB RAM, NO override)
        run_hardened_training_preflight(
            allowlist_key=ALLOWLIST_KEY,
            output_dir=run_dir,
            workspace_dir=workspace_dir,
            seed=seed,
            limits=PreflightV2Limits(),
            ram_override=None,
            gpu_lock_path=gpu_lock_path,
            run_registry=run_reg,
            seed42_run_registry=seed42_reg,
            seed42_selection_record_path=seed42_sel_p,
            human_replication_approval=human_replication_approval,
            yolo_config_dir=yolo_cfg_dir,
            project_root=project_root,
        )

        # I. Build fresh 73-class model from verified COCO yolo11s.pt initializer & train
        init_path = creg.resolve_checkpoint(
            cfg["initialization"]["primary_initializer_id"],
            split_protocol=spec.protocol,
            expected_model_family="yolo",
            use_case="generic_pretrained_initializer",
        )
        names_73 = list(
            yaml.safe_load((project_root / str(spec.expected_class_mapping_relpath)).read_text(encoding="utf-8"))[
                "names"
            ]
        )
        model = build_fresh_yolo11s_73_model_v4(
            initializer_ckpt_path=init_path,
            expected_initializer_sha256=cfg["initialization"]["primary_initializer_sha256"],
            names_73=names_73,
            seed=seed,
        )

        train_kwargs = build_yolo_explicit_kwargs_v4(
            cfg, workspace_dir=workspace_dir, project_dir=project_dir, run_name=run_name, seed=seed
        )
        model.train(**train_kwargs)

        best_pt = run_dir / "weights" / "best.pt"
        if not best_pt.is_file():
            raise YoloProtocolBRunnerError(f"Expected trained best.pt missing: {best_pt}")

        from ultralytics import YOLO

        final_model = YOLO(str(best_pt))
        if int(final_model.model.model[-1].nc) != 73 or len(final_model.names) != 73:
            raise YoloProtocolBRunnerError("Post-training YOLO model lost 73-class invariant!")

        val_res = final_model.val(
            data=str(workspace_dir / "data.yaml"),
            split="val",
            imgsz=int(cfg["evaluation"]["eval_imgsz"]),
            conf=float(cfg["evaluation"]["eval_conf"]),
            iou=float(cfg["evaluation"]["eval_iou"]),
            rect=bool(cfg["evaluation"]["eval_rect"]),
            augment=bool(cfg["evaluation"]["eval_augment"]),
        )
        cal_val_map50 = validate_finite_number(float(val_res.box.map50), "val/mAP50(B)")
        cal_val_map50_95 = validate_finite_number(float(val_res.box.map), "val/mAP50-95(B)")

        val_result_path = run_dir / "cal_val_validation_summary.json"
        val_result_path.write_text(
            json.dumps(
                {
                    "seed": seed,
                    "selection_split": "cal_val",
                    "val/mAP50(B)": cal_val_map50,
                    "val/mAP50-95(B)": cal_val_map50_95,
                    "expected_nc": 73,
                    "test_split_accessed": False,
                    "recorded_at_utc": datetime.now(timezone.utc).replace(microsecond=0).isoformat(),
                },
                indent=2,
            ),
            encoding="utf-8",
        )

        # J. Register checkpoint + cal_val selection record atomically in AppendOnlyRunRegistry
        model_id = cfg["governance"]["registered_model_id_template"].format(seed=seed)
        ckpt_sha = sha256_file(best_pt)
        run_reg.register_entries(
            models=[
                {
                    "model_id": model_id,
                    "model_family": "yolo",
                    "architecture": "YOLO11s",
                    "model_version": f"phase6c_rev4_seed{seed}",
                    "checkpoint_path": best_pt.relative_to(project_root).as_posix(),
                    "checkpoint_sha256": ckpt_sha,
                    "category": "mvtec_73",
                    "num_classes": 73,
                    "dataset_id": "phase6a_rev1:protocol_b",
                    "dataset_manifest_hash": spec.expected_manifest_sha256,
                    "split_protocol": spec.protocol,
                    "training_split": "train",
                    "calibration_split": "cal_val",
                    "evaluation_split": "test",
                    "training_seed": seed,
                    "input_resolution": "640x640",
                    "preprocessing_configuration": "yolo_ultralytics_letterbox",
                    "class_mapping_hash": spec.expected_class_mapping_sha256,
                    "scaler_reference": None,
                    "threshold_reference": None,
                    "calibration_method": "cal_val_best_pt_selection",
                    "training_provenance": {"experiment_id": spec.experiment_id, "runner": "yolo_protocol_b_runner_v4", "seed": seed},
                    "artifact_eligibility": "CLEAN_TRAINED_CHECKPOINT",
                    "creation_timestamp": datetime.now(timezone.utc).replace(microsecond=0).isoformat(),
                    "software_versions": {"torch": torch.__version__},
                }
            ]
        )
        create_and_register_selection_record(
            run_registry=run_reg,
            allowlist_key=ALLOWLIST_KEY,
            model_id=model_id,
            selection_metric="val/mAP50-95(B)",
            selection_value=cal_val_map50_95,
            best_epoch=1,
            cal_val_result_artifact_path=val_result_path,
            selection_record_path=run_dir / "checkpoint_selection_record.json",
            cal_val_status="COMPLETED_CAL_VAL",
            project_root=project_root,
        )

        return {
            "status": "TRAINING_AND_RUN_REGISTRY_COMPLETE",
            "experiment_id": spec.experiment_id,
            "seed": seed,
            "model_id": model_id,
            "checkpoint_sha256": ckpt_sha,
            "cal_val_map50_95": cal_val_map50_95,
            "run_registry_path": str(active_reg_path),
        }
    finally:
        gpu_lock.release()


def main() -> int:
    parser = argparse.ArgumentParser(description="Phase 6C Revision 4 YOLO11s Protocol B Runner")
    parser.add_argument("--seed", type=int, default=42, choices=[42, 123, 456])
    parser.add_argument("--execute", action="store_true", help="Run full Revision 3 hardened YOLO training.")
    args = parser.parse_args()
    print(json.dumps(run_yolo_protocol_b_v4(seed=args.seed, execute=bool(args.execute)), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
