"""Phase 6C Revision 5.1 — Hardened YOLO11s Protocol B Execution Runner.

Preserves Revision 2 (`non_destructive_materializer_v2.py`), Revision 4
(`yolo_protocol_b_runner_v4.py`), and Revision 5 (`yolo_protocol_b_runner_v5.py`)
byte-identically while fixing Ultralytics 8.4.84 trainer initialization in
`build_fresh_yolo11s_73_model_v5`:
  - Removes `'nc'` from trainer-facing `model.overrides` (preventing
    `SyntaxError: 'nc' is not a valid YOLO argument` in `DetectionTrainer`).
  - Sets `model.ckpt = {'model': dm73}` so `Model.train()` reuses the
    73-class COCO-initialized `DetectionModel` via `trainer.get_model(...)`
    instead of silently resetting to random weights on empty `model.ckpt == {}`.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import psutil
import torch
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from experiments.csdei_v1.phase6C_revision2.non_destructive_materializer_v2 import (
    APPROVED_MATERIALIZATION_SPECS,
)
from experiments.csdei_v1.phase6C_revision3.append_run_registry import AppendOnlyRunRegistry
from experiments.csdei_v1.phase6C_revision3.checkpoint_selection_evidence import (
    create_and_register_selection_record,
)
from experiments.csdei_v1.phase6C_revision3.hardened_training_preflight import (
    DEFAULT_GPU_LOCK_PATH,
    PreflightV2Limits,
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
from experiments.csdei_v1.phase6C_revision4.yolo_protocol_b_runner_v4 import (
    ALLOWLIST_KEY,
    APPROVED_SEEDS,
    YoloProtocolBRunnerError,
    _verify_locked_config_and_lockfile,
    build_yolo_explicit_kwargs_v4,
    build_yolo_protocol_b_dry_run_v4,
)
from experiments.csdei_v1.phase6C_revision5.non_destructive_materializer_v5 import (
    EXPECTED_REV2_MATERIALIZER_SHA256,
    MATERIALIZER_VERSION,
    REV2_MATERIALIZER_RELPATH,
    materialize_hardened_dataset_v5,
)
from experiments.csdei_v1.phase6C_revision5.yolo_protocol_b_runner_v5 import (
    EXPECTED_REV4_RUNNER_SHA256,
    _execute_with_safe_gpu_lock,
    _extract_epoch_stats,
    _query_nvidia_smi_snapshot,
)
from scripts.registry.calibration import validate_finite_number
from scripts.registry.canonical_registry import sha256_file

RUNNER_VERSION = "phase6c_revision5_1.yolo_protocol_b_runner_v5_1"
REV5_RUNNER_RELPATH = "experiments/csdei_v1/phase6C_revision5/yolo_protocol_b_runner_v5.py"
EXPECTED_REV5_RUNNER_SHA256 = "2d5e3ee8b0c2dbabd74040cc25b0479a78d872701ee1ad6338ccd1afaeae0a62"


def _verify_preserved_revisions(root: Path) -> dict[str, str]:
    rev2_sha = sha256_file(root / REV2_MATERIALIZER_RELPATH)
    rev4_sha = sha256_file(root / "experiments/csdei_v1/phase6C_revision4/yolo_protocol_b_runner_v4.py")
    rev5_sha = sha256_file(root / REV5_RUNNER_RELPATH)
    if rev2_sha != EXPECTED_REV2_MATERIALIZER_SHA256:
        raise YoloProtocolBRunnerError(f"Revision 2 materializer altered: {rev2_sha}")
    if rev4_sha != EXPECTED_REV4_RUNNER_SHA256:
        raise YoloProtocolBRunnerError(f"Revision 4 YOLO runner altered: {rev4_sha}")
    if rev5_sha != EXPECTED_REV5_RUNNER_SHA256:
        raise YoloProtocolBRunnerError(f"Revision 5 YOLO runner altered: {rev5_sha}")
    return {
        "rev2_preserved_sha256": rev2_sha,
        "rev4_preserved_sha256": rev4_sha,
        "rev5_preserved_sha256": rev5_sha,
    }


def build_fresh_yolo11s_73_model_v5(
    *,
    initializer_ckpt_path: Path,
    expected_initializer_sha256: str,
    names_73: list[str],
    seed: int,
) -> Any:
    """Construct fresh 73-class DetectionModel from generic COCO yolo11s.pt safe for Ultralytics 8.4.84 train().

    Preserves all compatible COCO backbone weights via `model.ckpt = {'model': dm73}` and
    removes `'nc'` from `model.overrides` so `DetectionTrainer` initializes without `SyntaxError`.
    """
    if len(names_73) != 73:
        raise YoloProtocolBRunnerError(f"Expected 73 class names, got {len(names_73)}.")
    if not initializer_ckpt_path.is_file():
        raise YoloProtocolBRunnerError(f"Initializer checkpoint missing: {initializer_ckpt_path}")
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
    if not matched:
        raise YoloProtocolBRunnerError("Zero compatible tensors transferred from COCO initializer!")
    dm73.load_state_dict(matched, strict=False)
    dm73.names = {i: n for i, n in enumerate(names_73)}

    model = YOLO("yolo11s.yaml")
    model.model = dm73
    model.task = "detect"
    model.overrides = {
        "model": "yolo11s.yaml",
        "task": "detect",
    }
    # Non-empty ckpt makes Model.train() pass self.model into trainer.get_model(weights=self.model)
    model.ckpt = {"model": dm73}

    assert "nc" not in model.overrides, "'nc' must NOT appear in trainer-facing model.overrides"
    assert model.overrides.get("model") == "yolo11s.yaml", "model override missing"
    assert model.overrides.get("task") == "detect", "task override missing"
    assert int(model.model.model[-1].nc) == 73, "YOLO head nc != 73"
    assert int(model.model.yaml["nc"]) == 73, "YOLO model.yaml nc != 73"
    assert len(model.names) == 73, "YOLO model names length != 73"
    assert bool(model.ckpt) is True, "model.ckpt must be truthy to preserve COCO weights in train()"
    return model


DEFAULT_REPLICATION_APPROVAL_PATH = (
    Path(__file__).resolve().parent / "human_replication_approval_seeds_123_456.json"
)


def load_human_replication_approval(approval_path: Path = DEFAULT_REPLICATION_APPROVAL_PATH) -> HumanReplicationApproval:
    """Load an explicit HumanReplicationApproval JSON artifact."""
    if not approval_path.is_file():
        raise YoloProtocolBRunnerError(f"HumanReplicationApproval file missing: {approval_path}")
    doc = json.loads(approval_path.read_text(encoding="utf-8"))
    return HumanReplicationApproval(
        approved_by=str(doc["approved_by"]),
        reason=str(doc["reason"]),
        approved_at_utc=str(doc["approved_at_utc"]),
        target_seeds=tuple(int(s) for s in doc["target_seeds"]),
        seed42_experiment_id=str(doc["seed42_experiment_id"]),
        seed42_selection_record_sha256=str(doc["seed42_selection_record_sha256"]),
    )


def build_yolo_protocol_b_dry_run_v5_1(
    *,
    seed: int = 42,
    project_root: Path = PROJECT_ROOT,
) -> dict[str, Any]:
    """Read-only dry run verifying protected revisions, manifests, config, and RAM gate."""
    if seed not in APPROVED_SEEDS:
        raise YoloProtocolBRunnerError(
            f"Unsupported seed={seed}; allowed={sorted(APPROVED_SEEDS)}"
        )
    root = project_root.resolve()
    preserved = _verify_preserved_revisions(root)
    v4_dry = build_yolo_protocol_b_dry_run_v4(seed=seed, project_root=root)
    return {
        **v4_dry,
        "runner": RUNNER_VERSION,
        "runner_v5_1_sha256": sha256_file(Path(__file__).resolve()),
        "materializer_version": MATERIALIZER_VERSION,
        "materializer_sha256": sha256_file(Path(__file__).resolve().parent / "non_destructive_materializer_v5.py"),
        **preserved,
        "lock_ordering": "PREFLIGHT_THEN_ATOMIC_LOCK_THEN_FINALLY_RELEASE",
        "model_builder": "build_fresh_yolo11s_73_model_v5",
    }


def run_yolo_protocol_b_v5_1(
    *,
    seed: int = 42,
    execute: bool = False,
    human_replication_approval: HumanReplicationApproval | None = None,
    project_root: Path = PROJECT_ROOT,
    gpu_lock_path: Path = DEFAULT_GPU_LOCK_PATH,
) -> dict[str, Any]:
    """Authoritative Revision 5.1 YOLO11s Protocol B entry point."""
    if not execute:
        return build_yolo_protocol_b_dry_run_v5_1(seed=seed, project_root=project_root)

    if seed not in APPROVED_SEEDS:
        raise YoloProtocolBRunnerError(
            f"Unsupported seed={seed}; allowed={sorted(APPROVED_SEEDS)}"
        )

    root = project_root.resolve()
    spec = APPROVED_MATERIALIZATION_SPECS[ALLOWLIST_KEY]
    preserved = _verify_preserved_revisions(root)

    # A. Immutable Phase 6B baseline registry verification
    baseline_sha = verify_baseline_registry_intact()
    creg = load_immutable_baseline_registry(project_root=root)

    # B. Locked config & lockfile verification
    cfg, cfg_sha = _verify_locked_config_and_lockfile(root)

    # C. Schema-validated manifest resolution via allowlist
    manifest_summary, _ = adapt_approved_manifest(ALLOWLIST_KEY, project_root=root)

    project_dir = (root / cfg["outputs"]["project_dir"]).resolve()
    run_name = cfg["outputs"]["run_name_template"].format(seed=seed)
    run_dir = project_dir / run_name
    workspace_dir = (root / spec.default_dest_relpath).resolve()
    run_reg_dir = project_dir.parent / "run_registries"

    yolo_cfg_dir = (root / cfg["outputs"]["yolo_config_dir"]).resolve()
    yolo_cfg_dir.mkdir(parents=True, exist_ok=True)
    os.environ["YOLO_CONFIG_DIR"] = str(yolo_cfg_dir)

    # E. Reuse verified existing Rev 5 workspace or materialize via Rev 5
    if not workspace_dir.exists():
        materialize_hardened_dataset_v5(ALLOWLIST_KEY, dest_root=workspace_dir, project_root=root)

    # F. Full disk-level SHA-256 & file inventory verification (zero test exposure)
    ws_verification = verify_workspace_full(allowlist_key=ALLOWLIST_KEY, workspace_dir=workspace_dir)

    # H. Prepare per-experiment AppendOnlyRunRegistry (isolated per-seed registry)
    seed42_reg_path = run_reg_dir / f"{spec.experiment_id}_seed42_run_registry.json"
    active_reg_path = run_reg_dir / f"{spec.experiment_id}_seed{seed}_run_registry.json"
    run_reg = AppendOnlyRunRegistry(
        registry_path=active_reg_path,
        experiment_id=spec.experiment_id,
        split_protocol=spec.protocol,
        parent_baseline_registry_hash=baseline_sha,
        experiment_config_hash=cfg_sha,
        project_root=root,
    )
    leftovers = run_reg.detect_incomplete_updates()
    if leftovers:
        raise YoloProtocolBRunnerError(
            f"Incomplete YOLO run registry temp files detected: {[p.name for p in leftovers]}"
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
            project_root=root,
        )
        seed42_sel_p = project_dir / "yolo11s_proto_b_seed42" / "checkpoint_selection_record.json"
        verify_seed42_for_replication(
            target_seed=seed,
            allowlist_key=ALLOWLIST_KEY,
            seed42_run_registry=seed42_reg,
            seed42_selection_record_path=seed42_sel_p,
            human_approval=human_replication_approval,
            project_root=root,
        )

    # D -> G: Preflight BEFORE SingleGPULock.acquire()
    def _run_preflight() -> dict[str, Any]:
        preflight = run_hardened_training_preflight(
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
            project_root=root,
        )
        t_a = torch.randn((512, 512), device="cuda:0")
        t_b = torch.randn((512, 512), device="cuda:0")
        cuda_chk = float((t_a @ t_b).sum().item())
        del t_a, t_b
        torch.cuda.empty_cache()
        preflight["real_cuda_tensor_op_checksum"] = round(cuda_chk, 4)
        return preflight

    def _run_training(preflight_info: dict[str, Any]) -> dict[str, Any]:
        started_utc = datetime.now(timezone.utc).replace(microsecond=0).isoformat()
        t0 = time.monotonic()
        torch.cuda.reset_peak_memory_stats(0)
        smi_before = _query_nvidia_smi_snapshot()
        avail_ram_before_gb, total_ram_gb = get_system_ram_gb()
        disk_before_gb = round(shutil.disk_usage(root).free / (1024**3), 2)

        # I. Build fresh 73-class model from verified COCO yolo11s.pt initializer & verify weight transfer
        init_path = creg.resolve_checkpoint(
            cfg["initialization"]["primary_initializer_id"],
            split_protocol=spec.protocol,
            expected_model_family="yolo",
            use_case="generic_pretrained_initializer",
        )
        init_sha = sha256_file(init_path)
        names_73 = list(
            yaml.safe_load((root / str(spec.expected_class_mapping_relpath)).read_text(encoding="utf-8"))["names"]
        )
        model = build_fresh_yolo11s_73_model_v5(
            initializer_ckpt_path=init_path,
            expected_initializer_sha256=cfg["initialization"]["primary_initializer_sha256"],
            names_73=names_73,
            seed=seed,
        )

        # Snapshot backbone weight hash before train() to confirm trainer retains COCO backbone
        init_conv0_sha = str(
            torch.sum(model.model.state_dict()["model.0.conv.weight"].float()).item()
        )
        trainer_init_state: dict[str, Any] = {"pretrain_routine_verified": False}
        telemetry_samples: list[dict[str, Any]] = []
        live_telem_path = project_dir / f"epoch_telemetry_seed{seed}_v5_1.jsonl"
        live_telem_path.parent.mkdir(parents=True, exist_ok=True)

        def _on_pretrain_routine_end(trainer: Any) -> None:
            unwrapped = trainer.model.module if hasattr(trainer.model, "module") else trainer.model
            head_nc = int(unwrapped.model[-1].nc)
            yaml_nc = int(unwrapped.yaml["nc"])
            if head_nc != 73 or yaml_nc != 73:
                raise YoloProtocolBRunnerError(
                    f"Trainer model lost 73-class invariant: head_nc={head_nc}, yaml_nc={yaml_nc}"
                )
            trainer_conv0_sum = str(
                torch.sum(unwrapped.state_dict()["model.0.conv.weight"].float().cpu()).item()
            )
            if trainer_conv0_sum != init_conv0_sha:
                raise YoloProtocolBRunnerError(
                    f"Trainer reset backbone weights: expected={init_conv0_sha}, got={trainer_conv0_sum}"
                )
            trainer_init_state["pretrain_routine_verified"] = True
            trainer_init_state["trainer_head_nc"] = head_nc
            trainer_init_state["trainer_yaml_nc"] = yaml_nc
            trainer_init_state["trainer_train_images"] = len(trainer.train_loader.dataset)
            trainer_init_state["trainer_val_images"] = len(trainer.test_loader.dataset)
            opt = getattr(trainer, "optimizer", None)
            if opt is not None:
                trainer_init_state["resolved_optimizer"] = opt.__class__.__name__
                trainer_init_state["resolved_param_groups"] = [
                    {
                        "lr": float(pg.get("lr", 0.0)),
                        "initial_lr": float(pg.get("initial_lr", pg.get("lr", 0.0))),
                        "weight_decay": float(pg.get("weight_decay", 0.0)),
                    }
                    for pg in opt.param_groups
                ]

        def _on_fit_epoch_end(trainer: Any) -> None:
            av_ram, _ = get_system_ram_gb()
            sample = {
                "ts_utc": datetime.now(timezone.utc).replace(microsecond=0).isoformat(),
                "epoch": int(getattr(trainer, "epoch", -1)) + 1,
                "avail_ram_gb": round(av_ram, 3),
                "vram_allocated_mb": round(torch.cuda.memory_allocated(0) / (1024**2), 2),
                "vram_reserved_mb": round(torch.cuda.memory_reserved(0) / (1024**2), 2),
                "cpu_pct": psutil.cpu_percent(interval=None),
                "disk_free_gb": round(shutil.disk_usage(root).free / (1024**3), 2),
                "metrics": {k: round(float(v), 5) for k, v in getattr(trainer, "metrics", {}).items() if isinstance(v, (int, float))},
                "nvidia_smi": _query_nvidia_smi_snapshot(),
            }
            telemetry_samples.append(sample)
            with live_telem_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(sample) + "\n")

        model.add_callback("on_pretrain_routine_end", _on_pretrain_routine_end)
        model.add_callback("on_fit_epoch_end", _on_fit_epoch_end)

        train_kwargs = build_yolo_explicit_kwargs_v4(
            cfg, workspace_dir=workspace_dir, project_dir=project_dir, run_name=run_name, seed=seed
        )
        model.train(**train_kwargs)

        if not trainer_init_state.get("pretrain_routine_verified"):
            raise YoloProtocolBRunnerError("Trainer pretrain routine callback never verified!")

        best_pt = run_dir / "weights" / "best.pt"
        last_pt = run_dir / "weights" / "last.pt"
        if not best_pt.is_file():
            raise YoloProtocolBRunnerError(f"Expected trained best.pt missing: {best_pt}")
        if not last_pt.is_file():
            raise YoloProtocolBRunnerError(f"Expected trained last.pt missing: {last_pt}")

        from ultralytics import YOLO

        final_best_model = YOLO(str(best_pt))
        final_last_model = YOLO(str(last_pt))
        if int(final_best_model.model.model[-1].nc) != 73 or len(final_best_model.names) != 73:
            raise YoloProtocolBRunnerError("Post-training best.pt model lost 73-class invariant!")
        if int(final_last_model.model.model[-1].nc) != 73 or len(final_last_model.names) != 73:
            raise YoloProtocolBRunnerError("Post-training last.pt model lost 73-class invariant!")

        val_res = final_best_model.val(
            data=str(workspace_dir / "data.yaml"),
            split="val",
            imgsz=int(cfg["evaluation"]["eval_imgsz"]),
            conf=float(cfg["evaluation"]["eval_conf"]),
            iou=float(cfg["evaluation"]["eval_iou"]),
            rect=bool(cfg["evaluation"]["eval_rect"]),
            augment=bool(cfg["evaluation"]["eval_augment"]),
        )
        cal_val_precision = validate_finite_number(float(val_res.box.mp), "val/precision(B)")
        cal_val_recall = validate_finite_number(float(val_res.box.mr), "val/recall(B)")
        cal_val_map50 = validate_finite_number(float(val_res.box.map50), "val/mAP50(B)")
        cal_val_map50_95 = validate_finite_number(float(val_res.box.map), "val/mAP50-95(B)")

        epoch_stats = _extract_epoch_stats(run_dir / "results.csv")
        best_epoch = int(epoch_stats["best_epoch"]) if epoch_stats["best_epoch"] is not None else 1

        val_result_path = run_dir / "cal_val_validation_summary.json"
        val_result_path.write_text(
            json.dumps(
                {
                    "seed": seed,
                    "selection_split": "cal_val",
                    "cal_val_images": 1214,
                    "epochs_completed": epoch_stats["epochs_completed"],
                    "best_epoch": best_epoch,
                    "val/precision(B)": cal_val_precision,
                    "val/recall(B)": cal_val_recall,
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

        best_sha = sha256_file(best_pt)
        last_sha = sha256_file(last_pt)
        completed_utc = datetime.now(timezone.utc).replace(microsecond=0).isoformat()
        wall_seconds = round(time.monotonic() - t0, 2)
        peak_vram_mb = round(torch.cuda.max_memory_allocated(0) / (1024**2), 2)
        smi_after = _query_nvidia_smi_snapshot()
        avail_ram_after_gb, _ = get_system_ram_gb()
        disk_after_gb = round(shutil.disk_usage(root).free / (1024**3), 2)

        # J. Register best checkpoint + cal_val selection record atomically in AppendOnlyRunRegistry
        model_id = cfg["governance"]["registered_model_id_template"].format(seed=seed)
        run_reg.register_entries(
            models=[
                {
                    "model_id": model_id,
                    "model_family": "yolo",
                    "architecture": "YOLO11s",
                    "model_version": f"phase6c_rev5_1_seed{seed}",
                    "checkpoint_path": best_pt.relative_to(root).as_posix(),
                    "checkpoint_sha256": best_sha,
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
                    "training_provenance": {
                        "experiment_id": spec.experiment_id,
                        "runner": RUNNER_VERSION,
                        "materializer_version": MATERIALIZER_VERSION,
                        "last_checkpoint_path": last_pt.relative_to(root).as_posix(),
                        "last_checkpoint_sha256": last_sha,
                        "epochs_completed": epoch_stats["epochs_completed"],
                        "best_epoch": best_epoch,
                        "seed": seed,
                    },
                    "artifact_eligibility": "CLEAN_TRAINED_CHECKPOINT",
                    "creation_timestamp": completed_utc,
                    "software_versions": {
                        "python": sys.version.split()[0],
                        "torch": torch.__version__,
                    },
                }
            ]
        )
        sel_record = create_and_register_selection_record(
            run_registry=run_reg,
            allowlist_key=ALLOWLIST_KEY,
            model_id=model_id,
            selection_metric="val/mAP50-95(B)",
            selection_value=cal_val_map50_95,
            best_epoch=best_epoch,
            cal_val_result_artifact_path=val_result_path,
            selection_record_path=run_dir / "checkpoint_selection_record.json",
            cal_val_status="COMPLETED_CAL_VAL",
            project_root=root,
        )

        summary_doc = {
            "status": "TRAINING_AND_RUN_REGISTRY_COMPLETE",
            "runner": RUNNER_VERSION,
            "runner_sha256": sha256_file(Path(__file__).resolve()),
            "materializer_version": MATERIALIZER_VERSION,
            "materializer_sha256": sha256_file(Path(__file__).resolve().parent / "non_destructive_materializer_v5.py"),
            **preserved,
            "experiment_id": spec.experiment_id,
            "protocol": spec.protocol,
            "seed": seed,
            "baseline_registry_sha256": baseline_sha,
            "pinned_baseline_registry_sha256": PINNED_BASELINE_REGISTRY_SHA256,
            "config_sha256": cfg_sha,
            "manifest_sha256": spec.expected_manifest_sha256,
            "manifest_summary": manifest_summary.to_dict(),
            "workspace_verification": ws_verification,
            "preflight": preflight_info,
            "initialization": {
                "initializer_path": init_path.relative_to(root).as_posix(),
                "initializer_sha256": init_sha,
                "fresh_73_class_head": True,
                "verified_nc": 73,
                "trainer_init_state": trainer_init_state,
            },
            "training_kwargs": train_kwargs,
            "started_at_utc": started_utc,
            "completed_at_utc": completed_utc,
            "wall_seconds": wall_seconds,
            "epochs_completed": epoch_stats["epochs_completed"],
            "best_epoch": best_epoch,
            "best_epoch_csv_metrics": epoch_stats["best_epoch_metrics"],
            "final_epoch_csv_metrics": epoch_stats["final_epoch_metrics"],
            "cal_val_metrics": {
                "val/precision(B)": cal_val_precision,
                "val/recall(B)": cal_val_recall,
                "val/mAP50(B)": cal_val_map50,
                "val/mAP50-95(B)": cal_val_map50_95,
            },
            "model_id": model_id,
            "best_checkpoint_path": best_pt.relative_to(root).as_posix(),
            "best_checkpoint_sha256": best_sha,
            "last_checkpoint_path": last_pt.relative_to(root).as_posix(),
            "last_checkpoint_sha256": last_sha,
            "selection_record_id": sel_record["record_id"],
            "selection_record_sha256": sel_record["record_sha256"],
            "run_registry_path": active_reg_path.relative_to(root).as_posix(),
            "hardware_telemetry": {
                "avail_ram_before_gb": round(avail_ram_before_gb, 3),
                "avail_ram_after_gb": round(avail_ram_after_gb, 3),
                "total_ram_gb": round(total_ram_gb, 3),
                "min_avail_ram_during_gb": min(
                    (s["avail_ram_gb"] for s in telemetry_samples),
                    default=round(avail_ram_after_gb, 3),
                ),
                "peak_vram_allocated_mb": peak_vram_mb,
                "disk_before_gb": disk_before_gb,
                "disk_after_gb": disk_after_gb,
                "nvidia_smi_before": smi_before,
                "nvidia_smi_after": smi_after,
                "epoch_samples_count": len(telemetry_samples),
                "live_telemetry_jsonl": live_telem_path.relative_to(root).as_posix(),
            },
            "test_split_accessed": False,
        }
        summary_path = run_dir / f"training_summary_yolo_b_seed{seed}.json"
        summary_path.write_text(json.dumps(summary_doc, indent=2), encoding="utf-8")
        return summary_doc

    return _execute_with_safe_gpu_lock(
        preflight_fn=_run_preflight,
        gpu_lock_path=gpu_lock_path,
        holder_id=f"{spec.experiment_id}:seed{seed}:pid{os.getpid()}",
        work_fn=_run_training,
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="Phase 6C Revision 5.1 YOLO11s Protocol B Runner")
    parser.add_argument("--seed", type=int, default=42, choices=[42, 123, 456])
    parser.add_argument("--execute", action="store_true", help="Run full Revision 5.1 hardened YOLO training.")
    parser.add_argument(
        "--replication-approval-json",
        type=Path,
        default=None,
        help="Path to HumanReplicationApproval JSON required for seeds 123/456.",
    )
    args = parser.parse_args()
    approval = None
    if args.execute and args.seed in (123, 456):
        approval = load_human_replication_approval(
            args.replication_approval_json or DEFAULT_REPLICATION_APPROVAL_PATH
        )
    print(
        json.dumps(
            run_yolo_protocol_b_v5_1(
                seed=args.seed,
                execute=bool(args.execute),
                human_replication_approval=approval,
            ),
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
