"""Phase 6C Revision 4 — Hardened PatchCore A1 Execution Runner.

Integrates ALL Revision 3 hardened controls and pre-materialization gates:
  1. Verifies immutable Phase 6B baseline registry hash.
  2. Verifies locked experiment configuration & config_lock_manifest hashes.
  3. Resolves & schema-validates approved A1 manifest via approved_manifest_schema_adapter.
  4. Runs pre-materialization RAM/GPU/VRAM/Disk/Package preflight BEFORE copying any image
     (keeps mandatory >= 4.0 GB RAM threshold; NO override; NO CPU fallback).
  5. Acquires SingleGPULock.
  6. Materializes via hardened_materializer (allowlist-only, real byte copies, 3,629 train, 0 cal, 0 test).
  7. Rehashes complete workspace via workspace_integrity_verifier.verify_workspace_full().
  8. Validates/creates per-experiment AppendOnlyRunRegistry + runs full preflight check.
  9. Trains sequential MVTec categories (batch_size=16, workers=0, 0 val/test, post_processor=False).
 10. Registers each category checkpoint, threshold-free provenance, CUDA peak VRAM, and RAM metrics atomically.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import subprocess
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
    PreflightV2Error,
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
from experiments.csdei_v1.phase6C_revision3.workspace_integrity_verifier import verify_workspace_full
from experiments.csdei_v1.phase6C_revision4.approved_manifest_schema_adapter import adapt_approved_manifest
from scripts.registry.canonical_registry import MVTEC_CATEGORIES, resolve_runtime_device, sha256_file
from scripts.registry.preprocessing import get_preprocessing_config

ALLOWLIST_KEY = "PATCHCORE_A1"


class PatchCoreA1RunnerError(RuntimeError):
    """Raised when Revision 4 PatchCore A1 invariants or controls fail."""


def _query_nvidia_smi_util() -> dict[str, Any] | None:
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=utilization.gpu,utilization.memory,memory.used,memory.free",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=5,
        ).strip()
        first = out.splitlines()[0].split(",")
        return {
            "gpu_util_pct": float(first[0].strip()),
            "mem_util_pct": float(first[1].strip()),
            "vram_used_mib": float(first[2].strip()),
            "vram_free_mib": float(first[3].strip()),
        }
    except Exception:
        return None


def _verify_locked_config_and_lockfile(project_root: Path) -> tuple[dict[str, Any], str]:
    spec = APPROVED_MATERIALIZATION_SPECS[ALLOWLIST_KEY]
    lock_p = (
        project_root
        / "experiments/csdei_v1/phase6C_revision1/final_approved_experiment_configs/config_lock_manifest.json"
    )
    if not lock_p.is_file() or sha256_file(lock_p) != EXPECTED_LOCK_MANIFEST_SHA256:
        raise PatchCoreA1RunnerError(f"config_lock_manifest.json SHA-256 verification failed: {lock_p}")
    cfg_p = project_root / spec.config_relpath
    if not cfg_p.is_file() or sha256_file(cfg_p) != spec.expected_config_sha256:
        raise PatchCoreA1RunnerError(f"Locked A1 config SHA-256 verification failed: {cfg_p}")
    cfg = yaml.safe_load(cfg_p.read_text(encoding="utf-8"))
    if cfg["calibration"]["enabled"] is not False or cfg["calibration"]["policy"] != "THRESHOLD_FREE_ONLY":
        raise PatchCoreA1RunnerError("A1 config must enforce threshold-free mode (calibration.enabled=False).")
    if int(cfg["resources"]["train_batch_size"]) != 16 or int(cfg["resources"]["num_workers"]) != 0:
        raise PatchCoreA1RunnerError("A1 requires train_batch_size=16 and num_workers=0.")
    return cfg, sha256_file(cfg_p)


def _pre_materialization_safety_gate(*, cfg: dict[str, Any], output_dir: Path, project_root: Path) -> dict[str, Any]:
    """Verify RAM >= 4 GB, RTX 2050 CUDA device 0, VRAM >= 2500 MB, disk, and versions BEFORE copying data."""
    import shutil
    import anomalib

    limits = PreflightV2Limits()
    if output_dir.exists():
        raise FileExistsError(f"Output directory already exists (overwrite forbidden): {output_dir}")

    avail_ram_gb, total_ram_gb = get_system_ram_gb()
    if avail_ram_gb < limits.min_avail_ram_gb:
        raise PreflightV2Error(
            f"Pre-materialization RAM gate blocked: {avail_ram_gb:.2f} GB < {limits.min_avail_ram_gb:.2f} GB."
        )
    if total_ram_gb < limits.min_total_ram_gb:
        raise PreflightV2Error(f"Total RAM {total_ram_gb:.2f} GB < {limits.min_total_ram_gb:.2f} GB.")

    resolve_runtime_device(cfg["resources"]["device_policy"])
    if not torch.cuda.is_available():
        raise PreflightV2Error("CUDA required; silent CPU fallback prohibited.")
    gpu_name = torch.cuda.get_device_name(0)
    if "RTX 2050" not in gpu_name:
        raise PreflightV2Error(f"Unexpected GPU device 0: {gpu_name!r}")
    free_vram_b, total_vram_b = torch.cuda.mem_get_info(0)
    free_vram_mb = free_vram_b / (1024**2)
    if free_vram_mb < limits.min_free_vram_mb:
        raise PreflightV2Error(f"Free VRAM {free_vram_mb:.1f} MB < {limits.min_free_vram_mb:.1f} MB.")

    free_disk_gb = shutil.disk_usage(project_root).free / (1024**3)
    if free_disk_gb < limits.min_free_disk_gb:
        raise PreflightV2Error(f"Free disk {free_disk_gb:.2f} GB < {limits.min_free_disk_gb:.2f} GB.")

    if anomalib.__version__ != limits.expected_anomalib_version:
        raise PreflightV2Error(f"Anomalib version {anomalib.__version__} != {limits.expected_anomalib_version}")
    if sys.version_info[:2] != (3, 12):
        raise PreflightV2Error(f"Python 3.12 required, got {sys.version.split()[0]}")

    return {
        "avail_ram_gb": round(avail_ram_gb, 3),
        "total_ram_gb": round(total_ram_gb, 3),
        "gpu_name": gpu_name,
        "free_vram_mb": round(free_vram_mb, 2),
        "total_vram_mb": round(total_vram_b / (1024**2), 2),
        "free_disk_gb": round(free_disk_gb, 2),
        "python_version": sys.version.split()[0],
        "torch_version": torch.__version__,
        "anomalib_version": anomalib.__version__,
    }


def build_patchcore_a1_dry_run_v4(*, project_root: Path = PROJECT_ROOT) -> dict[str, Any]:
    """Perform read-only dry-run checks without mutation or training."""
    spec = APPROVED_MATERIALIZATION_SPECS[ALLOWLIST_KEY]
    baseline_sha = verify_baseline_registry_intact()
    load_immutable_baseline_registry(project_root=project_root)
    cfg, cfg_sha = _verify_locked_config_and_lockfile(project_root)
    manifest_summary, _ = adapt_approved_manifest(ALLOWLIST_KEY, project_root=project_root)
    prep_cfg = get_preprocessing_config(cfg["model"]["preprocessing_configuration_id"])

    avail_ram_gb, total_ram_gb = get_system_ram_gb()
    ram_gate_passed = avail_ram_gb >= PreflightV2Limits().min_avail_ram_gb

    return {
        "runner": "patchcore_a1_runner_v4",
        "mode": "DRY_RUN_ONLY",
        "allowlist_key": ALLOWLIST_KEY,
        "experiment_id": spec.experiment_id,
        "protocol": spec.protocol,
        "baseline_registry_sha256": baseline_sha,
        "baseline_registry_pinned_sha256": PINNED_BASELINE_REGISTRY_SHA256,
        "locked_config_sha256": cfg_sha,
        "manifest_schema_adapter": manifest_summary.to_dict(),
        "preprocessing_configuration_id": prep_cfg.config_id,
        "train_batch_size": 16,
        "num_workers": 0,
        "calibration_enabled": False,
        "threshold_creation_permitted": False,
        "expected_train_images": 3629,
        "expected_cal_images": 0,
        "expected_test_excluded": 1725,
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


def run_patchcore_a1_v4(
    *,
    execute: bool = False,
    project_root: Path = PROJECT_ROOT,
    gpu_lock_path: Path = DEFAULT_GPU_LOCK_PATH,
) -> dict[str, Any]:
    """Authoritative PatchCore A1 entry point enforcing Revision 3 controls & hardware telemetry."""
    if not execute:
        return build_patchcore_a1_dry_run_v4(project_root=project_root)

    run_start_ts = time.perf_counter()
    spec = APPROVED_MATERIALIZATION_SPECS[ALLOWLIST_KEY]
    # A. Immutable Phase 6B baseline registry verification
    baseline_sha = verify_baseline_registry_intact()
    load_immutable_baseline_registry(project_root=project_root)

    # B. Locked config verification
    cfg, cfg_sha = _verify_locked_config_and_lockfile(project_root)

    # C. Schema-validated manifest resolution via allowlist
    manifest_summary, _ = adapt_approved_manifest(ALLOWLIST_KEY, project_root=project_root)

    output_dir = (project_root / cfg["outputs"]["root_dir"]).resolve()
    workspace_dir = (project_root / spec.default_dest_relpath).resolve()
    run_registry_path = output_dir.parent / "run_registries" / f"{spec.experiment_id}_run_registry.json"

    # Pre-materialization RAM/CUDA/VRAM/Disk/Package safety gate (stops before copying any files)
    if gpu_lock_path.exists():
        raise PreflightV2Error(f"Active GPU lock detected prior to execution: {gpu_lock_path}")
    pre_hw = _pre_materialization_safety_gate(cfg=cfg, output_dir=output_dir, project_root=project_root)

    # E. Materialize via hardened Rev 3 materializer if workspace does not exist
    if not workspace_dir.exists():
        materialize_hardened_dataset(ALLOWLIST_KEY, dest_root=workspace_dir, project_root=project_root)

    # F. Full disk re-scan & SHA-256 verification of complete workspace
    ws_verify = verify_workspace_full(allowlist_key=ALLOWLIST_KEY, workspace_dir=workspace_dir)

    # H. Create/validate per-experiment AppendOnlyRunRegistry (NEVER mutates Phase 6B baseline)
    run_reg = AppendOnlyRunRegistry(
        registry_path=run_registry_path,
        experiment_id=spec.experiment_id,
        split_protocol=spec.protocol,
        parent_baseline_registry_hash=baseline_sha,
        experiment_config_hash=cfg_sha,
        project_root=project_root,
    )
    run_reg.verify_and_load()

    # D. Full Revision 3 hardened training preflight (verifies no active GPU lock, >= 4.0 GB RAM, NO override)
    run_hardened_training_preflight(
        allowlist_key=ALLOWLIST_KEY,
        output_dir=output_dir,
        workspace_dir=workspace_dir,
        seed=int(cfg["model"]["seed"]),
        limits=PreflightV2Limits(),
        ram_override=None,
        gpu_lock_path=gpu_lock_path,
        run_registry=run_reg,
        project_root=project_root,
    )

    # Acquire exclusive single-GPU execution lock immediately before creating outputs & training
    gpu_lock = SingleGPULock(gpu_lock_path)
    gpu_lock.acquire(spec.experiment_id)
    try:

        # I. Execute sequential training only after all gates pass cleanly
        output_dir.mkdir(parents=True, exist_ok=False)
        from anomalib.data import Folder
        from anomalib.engine import Engine
        from anomalib.models import Patchcore
        from lightning.pytorch.callbacks import Callback

        class _TrainOnlyFolder(Folder):
            """Train-only Folder datamodule returning empty validation loader when val_split_mode='none'."""

            def val_dataloader(self):
                return []

        prep_cfg = get_preprocessing_config(cfg["model"]["preprocessing_configuration_id"])
        binary_class_hash = hashlib.sha256(b"binary_2class_normal_vs_anomaly").hexdigest()
        registered_models: list[str] = []
        per_category_reports: list[dict[str, Any]] = []
        total_trained_images = 0

        for cat in sorted(MVTEC_CATEGORIES):
            cat_t0 = time.perf_counter()
            if not torch.cuda.is_available():
                raise PreflightV2Error(f"CUDA unavailable before category {cat!r}.")
            torch.cuda.init()
            torch.cuda.reset_peak_memory_stats(0)
            free_vram_before_mb = torch.cuda.mem_get_info(0)[0] / (1024**2)
            alloc_before_mb = torch.cuda.memory_allocated(0) / (1024**2)
            avail_ram_before_gb, total_ram_gb = get_system_ram_gb()
            if avail_ram_before_gb < PreflightV2Limits().min_avail_ram_gb:
                raise PreflightV2Error(
                    f"Available RAM dropped below 4.0 GB before category {cat!r}: {avail_ram_before_gb:.2f} GB"
                )

            cat_out = output_dir / cat
            cat_out.mkdir(parents=True, exist_ok=True)
            train_dir = workspace_dir / cat / "train" / "good"
            cat_img_count = sum(1 for p in train_dir.glob("*") if p.is_file())

            datamodule = _TrainOnlyFolder(
                name=f"phase6c_rev4_a1_{cat}",
                normal_dir=train_dir,
                train_batch_size=16,
                eval_batch_size=16,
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
                post_processor=False,
                evaluator=False,
                visualizer=False,
            )

            cuda_telemetry: dict[str, Any] = {
                "model_on_cuda": False,
                "batch_on_cuda": False,
                "min_avail_ram_gb": avail_ram_before_gb,
                "gpu_samples": [],
            }

            class _CudaAndRamMonitor(Callback):
                def on_train_batch_start(self, trainer: Any, pl_module: Any, batch: Any, batch_idx: int) -> None:
                    if not cuda_telemetry["model_on_cuda"]:
                        on_cuda = any(p.is_cuda for p in pl_module.parameters())
                        if not on_cuda:
                            raise PatchCoreA1RunnerError(f"Model not placed on CUDA for {cat!r}!")
                        cuda_telemetry["model_on_cuda"] = True
                    img_t = getattr(batch, "image", None)
                    if img_t is None or not img_t.is_cuda:
                        raise PatchCoreA1RunnerError(f"Training input batch not on CUDA for {cat!r}!")
                    cuda_telemetry["batch_on_cuda"] = True
                    cur_avail, _ = get_system_ram_gb()
                    if cur_avail < cuda_telemetry["min_avail_ram_gb"]:
                        cuda_telemetry["min_avail_ram_gb"] = cur_avail
                    if batch_idx % 5 == 0:
                        smi = _query_nvidia_smi_util()
                        if smi is not None:
                            cuda_telemetry["gpu_samples"].append(smi)

            engine = Engine(
                accelerator="gpu",
                devices=1,
                limit_val_batches=0,
                num_sanity_val_steps=0,
                callbacks=[_CudaAndRamMonitor()],
                default_root_dir=str(cat_out),
            )
            engine.fit(model=model, datamodule=datamodule)

            if not cuda_telemetry["model_on_cuda"] or not cuda_telemetry["batch_on_cuda"]:
                raise PatchCoreA1RunnerError(f"CUDA verification hook failed for category {cat!r}.")
            if model.model.memory_bank.numel() == 0:
                raise PatchCoreA1RunnerError(f"Empty memory_bank after training {cat!r}.")

            peak_vram_mb = torch.cuda.max_memory_allocated(0) / (1024**2)
            cur_avail_after_fit, _ = get_system_ram_gb()
            min_avail_ram_gb = min(cuda_telemetry["min_avail_ram_gb"], cur_avail_after_fit)
            peak_ram_used_gb = round(total_ram_gb - min_avail_ram_gb, 3)

            ckpt_pt = cat_out / "model.pt"
            mb_shape = tuple(model.model.memory_bank.shape)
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

            # Release GPU model resources & verify cleanup before next category
            del engine, model, datamodule
            gc.collect()
            torch.cuda.empty_cache()
            alloc_after_release_mb = torch.cuda.memory_allocated(0) / (1024**2)
            free_vram_after_mb = torch.cuda.mem_get_info(0)[0] / (1024**2)
            cat_duration_s = round(time.perf_counter() - cat_t0, 2)
            max_gpu_util = max((s["gpu_util_pct"] for s in cuda_telemetry["gpu_samples"]), default=None)

            # J. Register category checkpoint & threshold-free provenance atomically
            model_entry = {
                "model_id": model_id,
                "model_family": "patchcore",
                "architecture": "Patchcore(wide_resnet50_2; layers=[layer2,layer3])",
                "model_version": "phase6c_rev4_a1_v1",
                "checkpoint_path": ckpt_pt.relative_to(project_root).as_posix(),
                "checkpoint_sha256": ckpt_sha,
                "category": cat,
                "num_classes": 2,
                "dataset_id": f"phase6a_rev1:patchcore_a1:{cat}",
                "dataset_manifest_hash": spec.expected_manifest_sha256,
                "split_protocol": spec.protocol,
                "training_split": "train_normal",
                "calibration_split": "NONE",
                "evaluation_split": "official_test",
                "training_seed": int(cfg["model"]["seed"]),
                "input_resolution": "256x256",
                "preprocessing_configuration": prep_cfg.config_id,
                "class_mapping_hash": binary_class_hash,
                "scaler_reference": None,
                "threshold_reference": None,
                "calibration_method": "NONE",
                "training_provenance": {
                    "experiment_id": spec.experiment_id,
                    "runner": "patchcore_a1_runner_v4",
                    "training_images": cat_img_count,
                    "memory_bank_shape": list(mb_shape),
                    "duration_seconds": cat_duration_s,
                    "gpu_device": pre_hw["gpu_name"],
                    "peak_vram_mb": round(peak_vram_mb, 2),
                    "peak_system_ram_used_gb": peak_ram_used_gb,
                    "alloc_vram_after_release_mb": round(alloc_after_release_mb, 2),
                },
                "artifact_eligibility": "CLEAN_TRAINED_CHECKPOINT",
                "creation_timestamp": datetime.now(timezone.utc).replace(microsecond=0).isoformat(),
                "software_versions": {"torch": torch.__version__, "anomalib": pre_hw["anomalib_version"]},
            }
            run_reg.register_entries(models=[model_entry])
            create_and_register_selection_record(
                run_registry=run_reg,
                allowlist_key=ALLOWLIST_KEY,
                model_id=model_id,
                selection_metric="a1/memory_bank_fit_only_threshold_free",
                selection_value=1.0,
                best_epoch=0,
                cal_val_result_artifact_path=None,
                selection_record_path=cat_out / "checkpoint_selection_record.json",
                cal_val_status="NONE_THRESHOLD_FREE_A1",
                project_root=project_root,
            )
            registered_models.append(model_id)
            total_trained_images += cat_img_count
            per_category_reports.append(
                {
                    "category": cat,
                    "training_image_count": cat_img_count,
                    "model_id": model_id,
                    "checkpoint_path": model_entry["checkpoint_path"],
                    "checkpoint_sha256": ckpt_sha,
                    "memory_bank_shape": list(mb_shape),
                    "config_sha256": cfg_sha,
                    "manifest_sha256": spec.expected_manifest_sha256,
                    "duration_seconds": cat_duration_s,
                    "gpu_device": pre_hw["gpu_name"],
                    "free_vram_before_mb": round(free_vram_before_mb, 2),
                    "alloc_vram_before_mb": round(alloc_before_mb, 2),
                    "peak_vram_mb": round(peak_vram_mb, 2),
                    "alloc_vram_after_release_mb": round(alloc_after_release_mb, 2),
                    "free_vram_after_mb": round(free_vram_after_mb, 2),
                    "max_observed_gpu_util_pct": max_gpu_util,
                    "min_avail_system_ram_gb": round(min_avail_ram_gb, 3),
                    "peak_system_ram_used_gb": peak_ram_used_gb,
                    "model_on_cuda": cuda_telemetry["model_on_cuda"],
                    "batch_on_cuda": cuda_telemetry["batch_on_cuda"],
                    "status": "COMPLETED",
                }
            )

        if len(per_category_reports) != 15 or total_trained_images != 3629:
            raise PatchCoreA1RunnerError(
                f"Incomplete A1 run: categories={len(per_category_reports)}, images={total_trained_images}"
            )

        total_duration_s = round(time.perf_counter() - run_start_ts, 2)
        summary_doc = {
            "status": "TRAINING_AND_RUN_REGISTRY_COMPLETE",
            "experiment_id": spec.experiment_id,
            "protocol": spec.protocol,
            "baseline_registry_sha256": baseline_sha,
            "config_sha256": cfg_sha,
            "manifest_sha256": spec.expected_manifest_sha256,
            "workspace_verification": ws_verify,
            "pre_materialization_hardware": pre_hw,
            "categories_completed": len(per_category_reports),
            "total_training_images": total_trained_images,
            "registered_models": registered_models,
            "registered_thresholds_count": 0,
            "scalers_fitted_count": 0,
            "test_images_accessed": False,
            "total_duration_seconds": total_duration_s,
            "run_registry_path": str(run_registry_path),
            "per_category": per_category_reports,
        }
        (output_dir / "training_summary_a1.json").write_text(json.dumps(summary_doc, indent=2), encoding="utf-8")
        return summary_doc
    finally:
        gpu_lock.release()


def main() -> int:
    parser = argparse.ArgumentParser(description="Phase 6C Revision 4 PatchCore A1 Runner")
    parser.add_argument("--execute", action="store_true", help="Run full Revision 3 hardened training pipeline.")
    args = parser.parse_args()
    print(json.dumps(run_patchcore_a1_v4(execute=bool(args.execute)), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
