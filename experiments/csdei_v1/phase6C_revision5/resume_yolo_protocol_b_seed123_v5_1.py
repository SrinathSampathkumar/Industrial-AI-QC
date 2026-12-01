"""Dedicated Safe Resume Runner for Phase 6C YOLO11s Protocol B — Seed 123 (Revision 5.1).

Resumes ONLY the interrupted Seed 123 experiment from:
  experiments/csdei_v1/phase6C_runs/yolo_protocol_b/yolo11s_proto_b_seed123/weights/last.pt

Guarantees:
  - Preserves Revision 2, Revision 4, Revision 5, and Revision 5.1 runners unchanged.
  - Never touches Seed 42 artifacts, never uses Seed 42 weights as initializer,
    never constructs a fresh random-head model, never creates a duplicate Seed 123 folder,
    and never executes Seed 456 or accesses the 484 sealed test images.
  - Enforces full Revision 3/5 hardware, RAM (>= 4.00 GB post-PyTorch), CUDA/VRAM,
    baseline registry, locked config, Seed 42 replication gate, and workspace SHA-256 checks.
  - Validates and archives only approved derived Ultralytics .cache files before running
    unmodified verify_workspace_full().
  - Verifies inside `on_pretrain_routine_end` that `start_epoch == last_ckpt_epoch + 1`,
    `save_dir` matches the existing Seed 123 directory, `seed == 123`, `nc == 73`,
    optimizer/scheduler/best_fitness are restored, and dataset splits equal 3,656 / 1,214.

Known Ultralytics 8.4.84 resume semantics:
  - Restores: EMA model weights, optimizer state dict (AdamW momentum/variance buffers),
    GradScaler state, `ema.updates`, `best_fitness`, `scheduler.last_epoch = start_epoch - 1`
    with deterministic `cos_lr` (`one_cycle`), `train_args`, and `results.csv` continuation.
  - Limitations: Ultralytics `last.pt` does not serialize Python/NumPy/PyTorch/CUDA RNG states
    (trainer re-calls `init_seeds(seed)` at startup) and `EarlyStopping` patience counter starts
    fresh from the resumed epoch while `trainer.best_fitness` preserves the historical best threshold.
"""

from __future__ import annotations

import argparse
import importlib
import json
import os
import shutil
import sys
import tempfile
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
    PreflightV2Error,
    PreflightV2Limits,
    get_system_ram_gb,
)
from experiments.csdei_v1.phase6C_revision3.immutable_baseline_registry import (
    PINNED_BASELINE_REGISTRY_SHA256,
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
    YoloProtocolBRunnerError,
    _verify_locked_config_and_lockfile,
)
from experiments.csdei_v1.phase6C_revision5.non_destructive_materializer_v5 import MATERIALIZER_VERSION
from experiments.csdei_v1.phase6C_revision5.yolo_cache_manager import (
    ALLOWED_GENERATED_CACHE_RELPATHS,
    validate_and_archive_yolo_caches,
)
from experiments.csdei_v1.phase6C_revision5.yolo_protocol_b_runner_v5 import (
    _execute_with_safe_gpu_lock,
    _extract_epoch_stats,
    _query_nvidia_smi_snapshot,
)
from experiments.csdei_v1.phase6C_revision5.yolo_protocol_b_runner_v5_1 import (
    DEFAULT_REPLICATION_APPROVAL_PATH,
    _verify_preserved_revisions,
    load_human_replication_approval,
)
from scripts.registry.calibration import validate_finite_number
from scripts.registry.canonical_registry import (
    RegistryIntegrityError,
    resolve_runtime_device,
    sha256_file,
)

RUNNER_VERSION = "phase6c_revision5_1.resume_yolo_protocol_b_seed123_v5_1"
SEED = 123


def _inspect_workspace_extras(workspace_dir: Path) -> dict[str, Any]:
    """Read-only check of extra files in workspace relative to file_copy_ledger.csv."""
    import csv

    ws = workspace_dir.resolve()
    ledger_p = ws / "file_copy_ledger.csv"
    with ledger_p.open("r", encoding="utf-8") as fh:
        lrows = list(csv.DictReader(fh))
    expected_set: set[str] = {"COMPLETION_MANIFEST.json", "file_copy_ledger.csv", "data.yaml"}
    for r in lrows:
        expected_set.add(r["dst_rel_image_path"])
        if r.get("dst_rel_label_path"):
            expected_set.add(r["dst_rel_label_path"])
    actual_files = {p.relative_to(ws).as_posix() for p in ws.rglob("*") if p.is_file()}
    extra_files = sorted(actual_files - expected_set)
    disallowed = [rel for rel in extra_files if rel not in ALLOWED_GENERATED_CACHE_RELPATHS]
    if disallowed:
        raise YoloProtocolBRunnerError(f"Unexpected non-cache extra file(s) in workspace: {disallowed}")
    return {
        "expected_file_count": len(expected_set),
        "actual_file_count": len(actual_files),
        "derived_cache_files": extra_files,
        "unexpected_extra_files": disallowed,
    }


def _ensure_ultralytics_imports(yolo_config_dir: Path | None, limits: PreflightV2Limits) -> None:
    if yolo_config_dir is not None:
        yolo_config_dir.mkdir(parents=True, exist_ok=True)
        (yolo_config_dir / "Ultralytics").mkdir(parents=True, exist_ok=True)
        os.environ["YOLO_CONFIG_DIR"] = str(yolo_config_dir)
        tmp_ctx = None
    elif "YOLO_CONFIG_DIR" not in os.environ:
        tmp_ctx = tempfile.TemporaryDirectory()
        (Path(tmp_ctx.name) / "Ultralytics").mkdir(parents=True, exist_ok=True)
        os.environ["YOLO_CONFIG_DIR"] = tmp_ctx.name
    else:
        tmp_ctx = None
    try:
        anomalib = importlib.import_module("anomalib")
        ultralytics = importlib.import_module("ultralytics")
    finally:
        if tmp_ctx is not None:
            tmp_ctx.cleanup()
    if anomalib.__version__ != limits.expected_anomalib_version:
        raise PreflightV2Error(f"Anomalib version {anomalib.__version__} != {limits.expected_anomalib_version}")
    if ultralytics.__version__ != limits.expected_ultralytics_version:
        raise PreflightV2Error(f"Ultralytics version {ultralytics.__version__} != {limits.expected_ultralytics_version}")


def inspect_seed123_resume_checkpoint(
    *,
    last_pt: Path,
    best_pt: Path | None,
    expected_run_dir: Path,
    cfg: dict[str, Any],
    yolo_config_dir: Path | None = None,
) -> dict[str, Any]:
    """Read-only verification that Seed 123 `last.pt` is valid and matches Protocol B config."""
    _ensure_ultralytics_imports(yolo_config_dir, PreflightV2Limits())
    if not last_pt.is_file():
        raise YoloProtocolBRunnerError(f"Seed 123 resume checkpoint missing: {last_pt}")

    last_sha = sha256_file(last_pt)
    best_sha = sha256_file(best_pt) if (best_pt is not None and best_pt.is_file()) else None

    ckpt = torch.load(str(last_pt), map_location="cpu", weights_only=False)
    epoch_0idx = ckpt.get("epoch")
    if epoch_0idx is None or int(epoch_0idx) < 0:
        raise YoloProtocolBRunnerError(f"Invalid checkpoint epoch in {last_pt}: {epoch_0idx!r}")
    epoch_0idx = int(epoch_0idx)

    total_epochs = int(cfg["training"]["epochs"])
    if epoch_0idx + 1 >= total_epochs:
        raise YoloProtocolBRunnerError(
            f"Seed 123 training already finished epoch {epoch_0idx + 1}/{total_epochs}; nothing to resume."
        )

    ema = ckpt.get("ema")
    if ema is None:
        raise YoloProtocolBRunnerError(f"Missing EMA weights in resume checkpoint: {last_pt}")
    ema_nc = int(ema.model[-1].nc)
    if ema_nc != 73 or len(getattr(ema, "names", {})) != 73:
        raise YoloProtocolBRunnerError(
            f"Resume checkpoint class-count mismatch: ema_nc={ema_nc}, names={len(getattr(ema, 'names', {}))}"
        )

    opt = ckpt.get("optimizer")
    if not isinstance(opt, dict) or not opt.get("state") or not opt.get("param_groups"):
        raise YoloProtocolBRunnerError(f"Missing/empty optimizer state in resume checkpoint: {last_pt}")

    scaler = ckpt.get("scaler")
    if not isinstance(scaler, dict) or "scale" not in scaler:
        raise YoloProtocolBRunnerError(f"Missing AMP GradScaler state in resume checkpoint: {last_pt}")

    best_fitness = ckpt.get("best_fitness")
    if best_fitness is None:
        raise YoloProtocolBRunnerError(f"Missing best_fitness in resume checkpoint: {last_pt}")

    ta = ckpt.get("train_args") or {}
    expected_checks = {
        "seed": SEED,
        "epochs": int(cfg["training"]["epochs"]),
        "batch": int(cfg["training"]["batch"]),
        "nbs": int(cfg["training"]["nbs"]),
        "imgsz": int(cfg["training"]["imgsz"]),
        "cos_lr": bool(cfg["training"]["cos_lr"]),
        "close_mosaic": int(cfg["training"]["close_mosaic"]),
        "patience": int(cfg["training"]["patience"]),
        "workers": int(cfg["training"]["workers"]),
        "cache": bool(cfg["training"]["cache"]),
        "amp": bool(cfg["training"]["amp"]),
        "deterministic": bool(cfg["training"]["deterministic"]),
        "name": expected_run_dir.name,
    }
    for key, exp_val in expected_checks.items():
        actual_val = ta.get(key)
        if actual_val != exp_val:
            raise YoloProtocolBRunnerError(
                f"Checkpoint train_args[{key!r}] mismatch: expected={exp_val!r}, actual={actual_val!r}"
            )
    ckpt_save_dir = Path(str(ta.get("save_dir", ""))).resolve()
    if ckpt_save_dir != expected_run_dir.resolve():
        raise YoloProtocolBRunnerError(
            f"Checkpoint save_dir mismatch: expected={expected_run_dir.resolve()}, actual={ckpt_save_dir}"
        )

    return {
        "last_pt": last_pt.as_posix(),
        "last_pt_sha256": last_sha,
        "best_pt": best_pt.as_posix() if (best_pt is not None and best_pt.is_file()) else None,
        "best_pt_sha256": best_sha,
        "saved_epoch_0idx": epoch_0idx,
        "completed_epochs": epoch_0idx + 1,
        "next_resume_epoch_1idx": epoch_0idx + 2,
        "total_epochs": total_epochs,
        "best_fitness": float(best_fitness),
        "ema_updates": int(ckpt.get("updates", 0)),
        "optimizer_state_entries": len(opt["state"]),
        "optimizer_param_groups": [{k: v for k, v in pg.items() if k != "params"} for pg in opt["param_groups"]],
        "scaler_state": scaler,
        "rng_state_saved_in_ckpt": False,
        "early_stopping_state_saved_in_ckpt": False,
        "scheduler_state_deterministic_from_epoch": True,
        "verified_nc": ema_nc,
    }


def resume_seed123_dry_run(
    *,
    human_replication_approval: HumanReplicationApproval | None = None,
    project_root: Path = PROJECT_ROOT,
    gpu_lock_path: Path = DEFAULT_GPU_LOCK_PATH,
) -> dict[str, Any]:
    """Read-only resume readiness check without launching training."""
    root = project_root.resolve()
    spec = APPROVED_MATERIALIZATION_SPECS[ALLOWLIST_KEY]
    preserved = _verify_preserved_revisions(root)
    baseline_sha = verify_baseline_registry_intact()
    cfg, cfg_sha = _verify_locked_config_and_lockfile(root)
    manifest_summary, _ = adapt_approved_manifest(ALLOWLIST_KEY, project_root=root)

    project_dir = (root / cfg["outputs"]["project_dir"]).resolve()
    run_name = cfg["outputs"]["run_name_template"].format(seed=SEED)
    run_dir = project_dir / run_name
    workspace_dir = (root / spec.default_dest_relpath).resolve()
    yolo_cfg_dir = (root / cfg["outputs"]["yolo_config_dir"]).resolve()
    run_reg_dir = project_dir.parent / "run_registries"

    ckpt_info = inspect_seed123_resume_checkpoint(
        last_pt=run_dir / "weights" / "last.pt",
        best_pt=run_dir / "weights" / "best.pt",
        expected_run_dir=run_dir,
        cfg=cfg,
        yolo_config_dir=yolo_cfg_dir,
    )

    seed42_reg = AppendOnlyRunRegistry(
        registry_path=run_reg_dir / f"{spec.experiment_id}_seed42_run_registry.json",
        experiment_id=spec.experiment_id,
        split_protocol=spec.protocol,
        parent_baseline_registry_hash=baseline_sha,
        experiment_config_hash=cfg_sha,
        project_root=root,
    )
    seed123_reg = AppendOnlyRunRegistry(
        registry_path=run_reg_dir / f"{spec.experiment_id}_seed{SEED}_run_registry.json",
        experiment_id=spec.experiment_id,
        split_protocol=spec.protocol,
        parent_baseline_registry_hash=baseline_sha,
        experiment_config_hash=cfg_sha,
        project_root=root,
    )
    leftovers = seed123_reg.detect_incomplete_updates()
    if leftovers:
        raise YoloProtocolBRunnerError(f"Incomplete Seed 123 run registry files: {[p.name for p in leftovers]}")
    seed123_doc = seed123_reg.verify_and_load()
    if seed123_doc.get("models"):
        raise YoloProtocolBRunnerError("Seed 123 run registry already contains registered models; resume disallowed.")

    approval = human_replication_approval or load_human_replication_approval(DEFAULT_REPLICATION_APPROVAL_PATH)
    seed_gate = verify_seed42_for_replication(
        target_seed=SEED,
        allowlist_key=ALLOWLIST_KEY,
        seed42_run_registry=seed42_reg,
        seed42_selection_record_path=project_dir / "yolo11s_proto_b_seed42" / "checkpoint_selection_record.json",
        human_approval=approval,
        project_root=root,
    )

    cache_report = _inspect_workspace_extras(workspace_dir)
    avail_ram_gb, total_ram_gb = get_system_ram_gb()
    free_vram_mb = (torch.cuda.mem_get_info(0)[0] / (1024**2)) if torch.cuda.is_available() else 0.0
    free_disk_gb = shutil.disk_usage(root).free / (1024**3)
    epoch_stats = _extract_epoch_stats(run_dir / "results.csv")

    return {
        "status": "RESUME_SEED123_DRY_RUN_READY",
        "runner": RUNNER_VERSION,
        "runner_sha256": sha256_file(Path(__file__).resolve()),
        **preserved,
        "baseline_registry_sha256": baseline_sha,
        "config_sha256": cfg_sha,
        "manifest_sha256": spec.expected_manifest_sha256,
        "manifest_summary": manifest_summary.to_dict(),
        "seed_gate": seed_gate,
        "gpu_lock_exists": gpu_lock_path.exists(),
        "hardware": {
            "avail_ram_gb": round(avail_ram_gb, 3),
            "total_ram_gb": round(total_ram_gb, 3),
            "cuda_available": torch.cuda.is_available(),
            "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
            "free_vram_mb": round(free_vram_mb, 1),
            "free_disk_gb": round(free_disk_gb, 2),
        },
        "checkpoint": ckpt_info,
        "results_csv_epochs": epoch_stats["epochs_completed"],
        "results_csv_best_epoch": epoch_stats["best_epoch"],
        "workspace_cache_report": cache_report,
    }


def resume_yolo_protocol_b_seed123(
    *,
    execute: bool = False,
    human_replication_approval: HumanReplicationApproval | None = None,
    project_root: Path = PROJECT_ROOT,
    gpu_lock_path: Path = DEFAULT_GPU_LOCK_PATH,
) -> dict[str, Any]:
    """Safely resume Seed 123 YOLO11s Protocol B training from existing `last.pt`."""
    if not execute:
        return resume_seed123_dry_run(
            human_replication_approval=human_replication_approval,
            project_root=project_root,
            gpu_lock_path=gpu_lock_path,
        )

    root = project_root.resolve()
    spec = APPROVED_MATERIALIZATION_SPECS[ALLOWLIST_KEY]
    preserved = _verify_preserved_revisions(root)
    limits = PreflightV2Limits()

    baseline_sha = verify_baseline_registry_intact()
    cfg, cfg_sha = _verify_locked_config_and_lockfile(root)
    manifest_summary, _ = adapt_approved_manifest(ALLOWLIST_KEY, project_root=root)

    if sha256_file(root / spec.manifest_relpath) != spec.expected_manifest_sha256:
        raise RegistryIntegrityError("Dataset manifest SHA-256 mismatch.")
    if spec.expected_class_mapping_relpath:
        if sha256_file(root / spec.expected_class_mapping_relpath) != spec.expected_class_mapping_sha256:
            raise RegistryIntegrityError("YOLO class mapping SHA-256 mismatch.")

    project_dir = (root / cfg["outputs"]["project_dir"]).resolve()
    run_name = cfg["outputs"]["run_name_template"].format(seed=SEED)
    run_dir = project_dir / run_name
    workspace_dir = (root / spec.default_dest_relpath).resolve()
    run_reg_dir = project_dir.parent / "run_registries"
    yolo_cfg_dir = (root / cfg["outputs"]["yolo_config_dir"]).resolve()
    _ensure_ultralytics_imports(yolo_cfg_dir, limits)

    last_pt = run_dir / "weights" / "last.pt"
    best_pt = run_dir / "weights" / "best.pt"
    pre_resume_ckpt_info = inspect_seed123_resume_checkpoint(
        last_pt=last_pt,
        best_pt=best_pt,
        expected_run_dir=run_dir,
        cfg=cfg,
        yolo_config_dir=yolo_cfg_dir,
    )

    seed42_reg = AppendOnlyRunRegistry(
        registry_path=run_reg_dir / f"{spec.experiment_id}_seed42_run_registry.json",
        experiment_id=spec.experiment_id,
        split_protocol=spec.protocol,
        parent_baseline_registry_hash=baseline_sha,
        experiment_config_hash=cfg_sha,
        project_root=root,
    )
    active_reg_path = run_reg_dir / f"{spec.experiment_id}_seed{SEED}_run_registry.json"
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
    seed123_doc = run_reg.verify_and_load()
    if seed123_doc.get("models"):
        raise YoloProtocolBRunnerError(
            "Seed 123 run registry already contains registered models; resume refused."
        )

    approval = human_replication_approval or load_human_replication_approval(DEFAULT_REPLICATION_APPROVAL_PATH)
    seed_gate = verify_seed42_for_replication(
        target_seed=SEED,
        allowlist_key=ALLOWLIST_KEY,
        seed42_run_registry=seed42_reg,
        seed42_selection_record_path=project_dir / "yolo11s_proto_b_seed42" / "checkpoint_selection_record.json",
        human_approval=approval,
        project_root=root,
    )

    # Archive any derived Ultralytics .cache files safely before strict workspace verification
    cache_archive_dir = run_dir / f"_ultralytics_cache_archive_resume_ep{pre_resume_ckpt_info['completed_epochs']}"
    cache_inspect = _inspect_workspace_extras(workspace_dir)
    if cache_inspect["derived_cache_files"]:
        cache_archive_result = validate_and_archive_yolo_caches(
            workspace_dir=workspace_dir,
            archive_dir=cache_archive_dir,
            project_root=root,
        )
        ws_verification = cache_archive_result["post_archive_workspace_verification"]
    else:
        cache_archive_result = {"status": "NO_CACHE_FILES_PRESENT"}
        ws_verification = verify_workspace_full(allowlist_key=ALLOWLIST_KEY, workspace_dir=workspace_dir)

    def _run_preflight() -> dict[str, Any]:
        if gpu_lock_path.exists():
            raise PreflightV2Error(f"Active GPU lock detected: {gpu_lock_path}")
        if not run_dir.is_dir():
            raise YoloProtocolBRunnerError(f"Existing Seed 123 run directory missing: {run_dir}")

        avail_ram_gb, total_ram_gb = get_system_ram_gb()
        if total_ram_gb < limits.min_total_ram_gb:
            raise PreflightV2Error(f"Total RAM {total_ram_gb:.2f} GB < {limits.min_total_ram_gb:.2f} GB.")
        if avail_ram_gb < limits.min_avail_ram_gb:
            raise PreflightV2Error(
                f"Insufficient available RAM: {avail_ram_gb:.2f} GB < {limits.min_avail_ram_gb:.2f} GB. "
                "Close background applications and retry."
            )

        resolve_runtime_device(cfg["resources"]["device_policy"])
        if not torch.cuda.is_available():
            raise PreflightV2Error("CUDA required; silent CPU fallback prohibited.")
        free_vram_mb = torch.cuda.mem_get_info(0)[0] / (1024**2)
        if free_vram_mb < limits.min_free_vram_mb:
            raise PreflightV2Error(f"Insufficient free VRAM: {free_vram_mb:.1f} MB < {limits.min_free_vram_mb:.1f} MB.")
        free_disk_gb = shutil.disk_usage(root).free / (1024**3)
        if free_disk_gb < limits.min_free_disk_gb:
            raise PreflightV2Error(f"Insufficient free disk: {free_disk_gb:.2f} GB < {limits.min_free_disk_gb:.2f} GB.")

        t_a = torch.randn((512, 512), device="cuda:0")
        t_b = torch.randn((512, 512), device="cuda:0")
        cuda_chk = float((t_a @ t_b).sum().item())
        del t_a, t_b
        torch.cuda.empty_cache()

        return {
            "status": "RESUME_SEED123_PREFLIGHT_PASS",
            "allowlist_key": ALLOWLIST_KEY,
            "experiment_id": spec.experiment_id,
            "protocol": spec.protocol,
            "seed": SEED,
            "baseline_registry_sha256": baseline_sha,
            "seed_gate": seed_gate,
            "cache_handling": cache_archive_result,
            "workspace_verification": ws_verification,
            "gpu_name": torch.cuda.get_device_name(0),
            "free_vram_mb": round(free_vram_mb, 1),
            "avail_ram_gb": round(avail_ram_gb, 3),
            "effective_min_avail_ram_gb": limits.min_avail_ram_gb,
            "free_disk_gb": round(free_disk_gb, 2),
            "real_cuda_tensor_op_checksum": round(cuda_chk, 4),
        }

    def _run_resume(preflight_info: dict[str, Any]) -> dict[str, Any]:
        started_utc = datetime.now(timezone.utc).replace(microsecond=0).isoformat()
        t0 = time.monotonic()
        torch.cuda.reset_peak_memory_stats(0)
        smi_before = _query_nvidia_smi_snapshot()
        avail_ram_before_gb, total_ram_gb = get_system_ram_gb()
        disk_before_gb = round(shutil.disk_usage(root).free / (1024**3), 2)

        from ultralytics import YOLO

        model = YOLO(str(last_pt))
        trainer_resume_state: dict[str, Any] = {"pretrain_routine_verified": False}
        telemetry_samples: list[dict[str, Any]] = []
        live_telem_path = project_dir / f"epoch_telemetry_seed{SEED}_v5_1.jsonl"
        live_telem_path.parent.mkdir(parents=True, exist_ok=True)

        expected_start_epoch = pre_resume_ckpt_info["completed_epochs"]

        def _on_pretrain_routine_end(trainer: Any) -> None:
            unwrapped = trainer.model.module if hasattr(trainer.model, "module") else trainer.model
            head_nc = int(unwrapped.model[-1].nc)
            yaml_nc = int(unwrapped.yaml["nc"])
            if head_nc != 73 or yaml_nc != 73:
                raise YoloProtocolBRunnerError(
                    f"Resumed trainer model lost 73-class invariant: head_nc={head_nc}, yaml_nc={yaml_nc}"
                )
            if Path(trainer.save_dir).resolve() != run_dir.resolve():
                raise YoloProtocolBRunnerError(
                    f"Resumed save_dir drifted: expected={run_dir.resolve()}, got={Path(trainer.save_dir).resolve()}"
                )
            if int(trainer.args.seed) != SEED:
                raise YoloProtocolBRunnerError(f"Resumed seed mismatch: expected={SEED}, got={trainer.args.seed}")
            if int(trainer.start_epoch) != expected_start_epoch:
                raise YoloProtocolBRunnerError(
                    f"Resumed start_epoch mismatch: expected={expected_start_epoch}, got={trainer.start_epoch}"
                )
            trainer_resume_state["pretrain_routine_verified"] = True
            trainer_resume_state["trainer_head_nc"] = head_nc
            trainer_resume_state["trainer_yaml_nc"] = yaml_nc
            trainer_resume_state["trainer_start_epoch_0idx"] = int(trainer.start_epoch)
            trainer_resume_state["trainer_start_epoch_1idx"] = int(trainer.start_epoch) + 1
            trainer_resume_state["trainer_best_fitness_restored"] = float(getattr(trainer, "best_fitness", 0.0) or 0.0)
            trainer_resume_state["scheduler_last_epoch_before_step"] = int(trainer.scheduler.last_epoch)
            trainer_resume_state["trainer_train_images"] = len(trainer.train_loader.dataset)
            trainer_resume_state["trainer_val_images"] = len(trainer.test_loader.dataset)
            opt = getattr(trainer, "optimizer", None)
            if opt is not None:
                trainer_resume_state["resolved_optimizer"] = opt.__class__.__name__
                trainer_resume_state["resolved_param_groups"] = [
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
                "resumed": True,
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

        model.train(resume=str(last_pt))

        if not trainer_resume_state.get("pretrain_routine_verified"):
            raise YoloProtocolBRunnerError("Resumed trainer pretrain routine callback never verified!")

        if not best_pt.is_file():
            raise YoloProtocolBRunnerError(f"Expected trained best.pt missing: {best_pt}")
        if not last_pt.is_file():
            raise YoloProtocolBRunnerError(f"Expected trained last.pt missing: {last_pt}")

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
                    "seed": SEED,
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
                    "resumed_from_epoch": pre_resume_ckpt_info["completed_epochs"],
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

        model_id = cfg["governance"]["registered_model_id_template"].format(seed=SEED)
        run_reg.register_entries(
            models=[
                {
                    "model_id": model_id,
                    "model_family": "yolo",
                    "architecture": "YOLO11s",
                    "model_version": f"phase6c_rev5_1_seed{SEED}",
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
                    "training_seed": SEED,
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
                        "resumed_from_epoch": pre_resume_ckpt_info["completed_epochs"],
                        "resumed_from_last_pt_sha256": pre_resume_ckpt_info["last_pt_sha256"],
                        "epochs_completed": epoch_stats["epochs_completed"],
                        "best_epoch": best_epoch,
                        "seed": SEED,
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
            "seed": SEED,
            "baseline_registry_sha256": baseline_sha,
            "pinned_baseline_registry_sha256": PINNED_BASELINE_REGISTRY_SHA256,
            "config_sha256": cfg_sha,
            "manifest_sha256": spec.expected_manifest_sha256,
            "manifest_summary": manifest_summary.to_dict(),
            "workspace_verification": ws_verification,
            "preflight": preflight_info,
            "resumed_from_checkpoint": {
                "pre_resume_checkpoint": pre_resume_ckpt_info,
                "trainer_resume_state": trainer_resume_state,
            },
            "started_at_utc": started_utc,
            "completed_at_utc": completed_utc,
            "resumed_segment_wall_seconds": wall_seconds,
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
                "resumed_epoch_samples_count": len(telemetry_samples),
                "live_telemetry_jsonl": live_telem_path.relative_to(root).as_posix(),
            },
            "test_split_accessed": False,
        }
        summary_path = run_dir / f"training_summary_yolo_b_seed{SEED}.json"
        summary_path.write_text(json.dumps(summary_doc, indent=2), encoding="utf-8")
        return summary_doc

    return _execute_with_safe_gpu_lock(
        preflight_fn=_run_preflight,
        gpu_lock_path=gpu_lock_path,
        holder_id=f"{spec.experiment_id}:seed{SEED}_resume:pid{os.getpid()}",
        work_fn=_run_resume,
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="Dedicated Safe Resume Runner for Seed 123 (Rev 5.1)")
    parser.add_argument("--execute", action="store_true", help="Resume Seed 123 training from last.pt.")
    parser.add_argument(
        "--replication-approval-json",
        type=Path,
        default=DEFAULT_REPLICATION_APPROVAL_PATH,
        help="Path to HumanReplicationApproval JSON.",
    )
    args = parser.parse_args()
    approval = load_human_replication_approval(args.replication_approval_json)
    result = resume_yolo_protocol_b_seed123(
        execute=bool(args.execute),
        human_replication_approval=approval,
    )
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
