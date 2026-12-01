"""Phase 6C Revision 4 — Hardened PatchCore A1 Resume Runner (Categories 5..15).

Resumes an interrupted PatchCore A1 run cleanly from category 'grid' through 'zipper':
  1. Verifies immutable Phase 6B baseline registry hash (`9d9c94f5...`).
  2. Verifies locked A1 configuration, config_lock_manifest.json, and schema-adapted manifest.
  3. Re-verifies ALL four previously completed categories (`bottle`, `cable`, `capsule`, `carpet`)
     on disk SHA-256 and inside AppendOnlyRunRegistry (zero retraining or overwriting).
  4. Re-verifies existing `datasets_a1_train` workspace (all 3,629 normal training images, 0 cal, 0 test).
  5. Verifies `grid/` and all remaining categories have no partial/conflicting directory or duplicate IDs.
  6. Validates dry-run / hardware preflight (`RAM >= 4.0 GB`, `RTX 2050` CUDA 0, `VRAM >= 2,500 MB`).
  7. Sequentially trains remaining 11 categories (`grid` -> `zipper`), printing & logging full per-category
     telemetry, registering each model + selection record atomically into the existing AppendOnlyRunRegistry.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch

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
    SingleGPULock,
    get_system_ram_gb,
)
from experiments.csdei_v1.phase6C_revision3.immutable_baseline_registry import (
    PINNED_BASELINE_REGISTRY_SHA256,
    load_immutable_baseline_registry,
    verify_baseline_registry_intact,
)
from experiments.csdei_v1.phase6C_revision3.workspace_integrity_verifier import verify_workspace_full
from experiments.csdei_v1.phase6C_revision4.approved_manifest_schema_adapter import adapt_approved_manifest
from experiments.csdei_v1.phase6C_revision4.patchcore_a1_runner_v4 import (
    ALLOWLIST_KEY,
    PatchCoreA1RunnerError,
    _verify_locked_config_and_lockfile,
)
from scripts.registry.canonical_registry import MVTEC_CATEGORIES, resolve_runtime_device, sha256_file
from scripts.registry.preprocessing import get_preprocessing_config

EXPECTED_COMPLETED_FIRST_FOUR = {
    "bottle": "1d083a2e52a16a027d7c2d93d4b14134b2f69773c97e09be23739f930723f23c",
    "cable": "215cdfc26f61ebd8beee5f7fa6d84e39890f12ef21d168861f00170a3d71c7aa",
    "capsule": "df645c56ba91c43c150f2522915010c84ec54e664a2bba4294b263bf5519bb9c",
    "carpet": "3871c4105ad5087fb315649614d8fd651a5e36724c4974f15c9246059dde856f",
}

APPROVED_REMAINING_ORDER = (
    "grid",
    "hazelnut",
    "leather",
    "metal_nut",
    "pill",
    "screw",
    "tile",
    "toothbrush",
    "transistor",
    "wood",
    "zipper",
)


def _query_nvidia_smi_full() -> dict[str, Any] | None:
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=utilization.gpu,utilization.memory,memory.used,memory.free,temperature.gpu",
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
            "temp_c": float(first[4].strip()),
        }
    except Exception:
        return None


def _verify_resume_preconditions(
    *,
    project_root: Path,
    verify_workspace_hashes: bool = True,
    gpu_lock_path: Path = DEFAULT_GPU_LOCK_PATH,
) -> dict[str, Any]:
    spec = APPROVED_MATERIALIZATION_SPECS[ALLOWLIST_KEY]
    baseline_sha = verify_baseline_registry_intact()
    load_immutable_baseline_registry(project_root=project_root)
    cfg, cfg_sha = _verify_locked_config_and_lockfile(project_root)
    manifest_summary, _ = adapt_approved_manifest(ALLOWLIST_KEY, project_root=project_root)
    prep_cfg = get_preprocessing_config(cfg["model"]["preprocessing_configuration_id"])

    output_dir = (project_root / cfg["outputs"]["root_dir"]).resolve()
    workspace_dir = (project_root / spec.default_dest_relpath).resolve()
    run_registry_path = output_dir.parent / "run_registries" / f"{spec.experiment_id}_run_registry.json"

    if not output_dir.is_dir():
        raise PatchCoreA1RunnerError(f"Expected existing A1 output directory missing: {output_dir}")
    if not run_registry_path.is_file():
        raise PatchCoreA1RunnerError(f"Expected existing A1 run registry missing: {run_registry_path}")
    if gpu_lock_path.exists():
        raise PreflightV2Error(f"Active GPU lock detected: {gpu_lock_path}")

    run_reg = AppendOnlyRunRegistry(
        registry_path=run_registry_path,
        experiment_id=spec.experiment_id,
        split_protocol=spec.protocol,
        parent_baseline_registry_hash=baseline_sha,
        experiment_config_hash=cfg_sha,
        project_root=project_root,
    )
    if run_reg.detect_incomplete_updates():
        raise PatchCoreA1RunnerError("Incomplete temp files detected in A1 run registry.")
    reg_doc = run_reg.verify_and_load()
    if reg_doc["thresholds"]:
        raise PatchCoreA1RunnerError("A1 run registry unexpectedly contains threshold entries.")

    # Verify all already-registered models & their selection records
    models_by_cat: dict[str, dict[str, Any]] = {}
    for m in reg_doc["models"]:
        cat = str(m["category"])
        if cat in models_by_cat:
            raise PatchCoreA1RunnerError(f"Duplicate category {cat!r} in run registry.")
        if m["split_protocol"] != spec.protocol:
            raise PatchCoreA1RunnerError(f"Protocol mismatch on {m['model_id']!r}")
        if m["dataset_manifest_hash"] != spec.expected_manifest_sha256:
            raise PatchCoreA1RunnerError(f"Manifest hash mismatch on {m['model_id']!r}")
        if m["preprocessing_configuration"] != prep_cfg.config_id:
            raise PatchCoreA1RunnerError(f"Preprocessing mismatch on {m['model_id']!r}")
        if m["artifact_eligibility"] != "CLEAN_TRAINED_CHECKPOINT":
            raise PatchCoreA1RunnerError(f"Eligibility mismatch on {m['model_id']!r}")
        ckpt_p = (project_root / m["checkpoint_path"]).resolve()
        if not ckpt_p.is_file():
            raise PatchCoreA1RunnerError(f"Registered checkpoint missing: {ckpt_p}")
        actual_sha = sha256_file(ckpt_p)
        if actual_sha != m["checkpoint_sha256"]:
            raise PatchCoreA1RunnerError(f"Checkpoint SHA-256 drift for {cat!r}: {actual_sha} != {m['checkpoint_sha256']}")
        models_by_cat[cat] = m

    for exp_cat, exp_sha in EXPECTED_COMPLETED_FIRST_FOUR.items():
        if exp_cat not in models_by_cat:
            raise PatchCoreA1RunnerError(f"Missing expected completed category {exp_cat!r} in run registry.")
        if models_by_cat[exp_cat]["checkpoint_sha256"] != exp_sha:
            raise PatchCoreA1RunnerError(
                f"Expected SHA mismatch for {exp_cat!r}: {models_by_cat[exp_cat]['checkpoint_sha256']} != {exp_sha}"
            )

    # Determine exact remaining categories in strict approved sequence
    remaining = [c for c in APPROVED_REMAINING_ORDER if c not in models_by_cat]
    if not remaining:
        raise PatchCoreA1RunnerError("All 15 categories already completed; resume not applicable.")

    # Fail-closed check: no partial/unregistered output directory may exist for next/remaining categories!
    for rem_cat in remaining:
        rem_dir = output_dir / rem_cat
        if rem_dir.exists():
            entries = [p.name for p in rem_dir.iterdir()]
            raise PatchCoreA1RunnerError(
                f"Incomplete/unregistered directory already exists for {rem_cat!r} at {rem_dir}: entries={entries}"
            )

    # Full workspace verification (recomputes all 3,629 image SHA-256s)
    ws_verify = (
        verify_workspace_full(allowlist_key=ALLOWLIST_KEY, workspace_dir=workspace_dir)
        if verify_workspace_hashes
        else {"status": "SKIPPED_FAST_DRY_RUN"}
    )

    # Hardware, CUDA, RAM, Disk & Package versions
    import anomalib

    limits = PreflightV2Limits()
    avail_ram_gb, total_ram_gb = get_system_ram_gb()
    resolve_runtime_device(cfg["resources"]["device_policy"])
    cuda_ok = torch.cuda.is_available()
    gpu_name = torch.cuda.get_device_name(0) if cuda_ok else "NONE"
    free_vram_b, tot_vram_b = torch.cuda.mem_get_info(0) if cuda_ok else (0, 0)
    free_vram_mb = free_vram_b / (1024**2)
    free_disk_gb = shutil.disk_usage(project_root).free / (1024**3)
    smi = _query_nvidia_smi_full()

    return {
        "spec": spec,
        "cfg": cfg,
        "cfg_sha": cfg_sha,
        "baseline_sha": baseline_sha,
        "prep_cfg": prep_cfg,
        "output_dir": output_dir,
        "workspace_dir": workspace_dir,
        "run_registry_path": run_registry_path,
        "run_reg": run_reg,
        "reg_doc": reg_doc,
        "completed_categories": sorted(models_by_cat.keys()),
        "completed_models_by_cat": models_by_cat,
        "remaining_categories": remaining,
        "workspace_verification": ws_verify,
        "manifest_summary": manifest_summary.to_dict(),
        "hardware": {
            "avail_ram_gb": round(avail_ram_gb, 3),
            "total_ram_gb": round(total_ram_gb, 3),
            "ram_gate_passed": avail_ram_gb >= limits.min_avail_ram_gb and total_ram_gb >= limits.min_total_ram_gb,
            "cuda_available": cuda_ok,
            "gpu_name": gpu_name,
            "vram_free_mb": round(free_vram_mb, 2),
            "vram_total_mb": round(tot_vram_b / (1024**2), 2),
            "vram_gate_passed": cuda_ok and ("RTX 2050" in gpu_name) and free_vram_mb >= limits.min_free_vram_mb,
            "disk_free_gb": round(free_disk_gb, 2),
            "disk_gate_passed": free_disk_gb >= limits.min_free_disk_gb,
            "python_version": sys.version.split()[0],
            "torch_version": torch.__version__,
            "anomalib_version": anomalib.__version__,
            "versions_ok": anomalib.__version__ == limits.expected_anomalib_version and sys.version_info[:2] == (3, 12),
            "nvidia_smi": smi,
        },
    }


def build_patchcore_a1_resume_dry_run_v4(*, project_root: Path = PROJECT_ROOT) -> dict[str, Any]:
    state = _verify_resume_preconditions(project_root=project_root, verify_workspace_hashes=True)
    hw = state["hardware"]
    return {
        "runner": "patchcore_a1_resume_runner_v4",
        "mode": "RESUME_DRY_RUN_VALIDATED",
        "experiment_id": state["spec"].experiment_id,
        "protocol": state["spec"].protocol,
        "baseline_registry_sha256": state["baseline_sha"],
        "config_sha256": state["cfg_sha"],
        "manifest_sha256": state["spec"].expected_manifest_sha256,
        "completed_verified_categories": state["completed_categories"],
        "remaining_categories_order": state["remaining_categories"],
        "next_category": state["remaining_categories"][0],
        "grid_dir_clean": not (state["output_dir"] / "grid").exists(),
        "workspace_verification": state["workspace_verification"],
        "hardware": hw,
        "all_gates_ready": bool(hw["ram_gate_passed"] and hw["vram_gate_passed"] and hw["disk_gate_passed"] and hw["versions_ok"]),
        "training_executed": False,
        "thresholds_or_scalers_fitted": False,
        "test_images_accessed": False,
    }


def run_patchcore_a1_resume_v4(
    *,
    execute: bool = False,
    project_root: Path = PROJECT_ROOT,
    gpu_lock_path: Path = DEFAULT_GPU_LOCK_PATH,
) -> dict[str, Any]:
    if not execute:
        return build_patchcore_a1_resume_dry_run_v4(project_root=project_root)

    resume_start_ts = time.perf_counter()
    state = _verify_resume_preconditions(project_root=project_root, verify_workspace_hashes=True, gpu_lock_path=gpu_lock_path)
    hw = state["hardware"]
    if not hw["ram_gate_passed"]:
        raise PreflightV2Error(f"Available RAM {hw['avail_ram_gb']:.2f} GB < 4.0 GB (or total < 14 GB).")
    if not hw["vram_gate_passed"]:
        raise PreflightV2Error(f"GPU/VRAM gate failed: {hw}")
    if not hw["disk_gate_passed"]:
        raise PreflightV2Error(f"Disk space gate failed: {hw['disk_free_gb']} GB")
    if not hw["versions_ok"]:
        raise PreflightV2Error(f"Version check failed: {hw}")

    spec = state["spec"]
    cfg = state["cfg"]
    cfg_sha = state["cfg_sha"]
    baseline_sha = state["baseline_sha"]
    prep_cfg = state["prep_cfg"]
    output_dir: Path = state["output_dir"]
    workspace_dir: Path = state["workspace_dir"]
    run_reg: AppendOnlyRunRegistry = state["run_reg"]

    gpu_lock = SingleGPULock(gpu_lock_path)
    gpu_lock.acquire(f"{spec.experiment_id}:resume")
    try:
        from anomalib.data import Folder
        from anomalib.engine import Engine
        from anomalib.models import Patchcore
        from lightning.pytorch.callbacks import Callback

        class _TrainOnlyFolder(Folder):
            def val_dataloader(self):
                return []

        binary_class_hash = hashlib.sha256(b"binary_2class_normal_vs_anomaly").hexdigest()
        resumed_reports: list[dict[str, Any]] = []
        completed_count = len(state["completed_categories"])

        for cat in state["remaining_categories"]:
            cat_t0 = time.perf_counter()
            if not torch.cuda.is_available():
                raise PreflightV2Error(f"CUDA unavailable before category {cat!r}.")
            torch.cuda.init()
            torch.cuda.reset_peak_memory_stats(0)
            gpu_name = torch.cuda.get_device_name(0)
            if "RTX 2050" not in gpu_name:
                raise PreflightV2Error(f"Unexpected GPU 0: {gpu_name!r}")

            free_vram_before_mb = torch.cuda.mem_get_info(0)[0] / (1024**2)
            if free_vram_before_mb < PreflightV2Limits().min_free_vram_mb:
                raise PreflightV2Error(
                    f"Free VRAM below 2500 MB before {cat!r}: {free_vram_before_mb:.1f} MB"
                )
            avail_ram_before_gb, total_ram_gb = get_system_ram_gb()
            if avail_ram_before_gb < PreflightV2Limits().min_avail_ram_gb:
                raise PreflightV2Error(
                    f"Available RAM dropped below 4.0 GB before category {cat!r}: {avail_ram_before_gb:.2f} GB"
                )

            # Assert category directory & registry remain clean
            cat_out = output_dir / cat
            if cat_out.exists():
                raise PatchCoreA1RunnerError(f"Refusing to overwrite existing directory: {cat_out}")
            cat_out.mkdir(parents=True, exist_ok=False)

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
            }

            class _CudaAndRamMonitor(Callback):
                def on_train_batch_start(self, trainer: Any, pl_module: Any, batch: Any, batch_idx: int) -> None:
                    if not cuda_telemetry["model_on_cuda"]:
                        if not any(p.is_cuda for p in pl_module.parameters()):
                            raise PatchCoreA1RunnerError(f"Model not on CUDA for {cat!r}!")
                        cuda_telemetry["model_on_cuda"] = True
                    img_t = getattr(batch, "image", None)
                    if img_t is None or not img_t.is_cuda:
                        raise PatchCoreA1RunnerError(f"Input batch not on CUDA for {cat!r}!")
                    cuda_telemetry["batch_on_cuda"] = True
                    cur_avail, _ = get_system_ram_gb()
                    if cur_avail < cuda_telemetry["min_avail_ram_gb"]:
                        cuda_telemetry["min_avail_ram_gb"] = cur_avail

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
                raise PatchCoreA1RunnerError(f"CUDA verification failed for {cat!r}.")
            if model.model.memory_bank.numel() == 0:
                raise PatchCoreA1RunnerError(f"Empty memory_bank after training {cat!r}.")

            peak_vram_mb = torch.cuda.max_memory_allocated(0) / (1024**2)
            cur_avail_after_fit, _ = get_system_ram_gb()
            min_avail_ram_gb = min(cuda_telemetry["min_avail_ram_gb"], cur_avail_after_fit)
            peak_ram_used_gb = round(total_ram_gb - min_avail_ram_gb, 3)
            smi_end = _query_nvidia_smi_full()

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
            if sha256_file(ckpt_pt) != ckpt_sha:
                raise PatchCoreA1RunnerError(f"Immediate SHA-256 verification failed for {ckpt_pt}")

            model_id = cfg["governance"]["registered_model_id_template"].format(category=cat)

            del engine, model, datamodule
            gc.collect()
            torch.cuda.empty_cache()
            alloc_after_release_mb = torch.cuda.memory_allocated(0) / (1024**2)
            cat_duration_s = round(time.perf_counter() - cat_t0, 2)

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
                    "runner": "patchcore_a1_resume_runner_v4",
                    "training_images": cat_img_count,
                    "memory_bank_shape": list(mb_shape),
                    "duration_seconds": cat_duration_s,
                    "gpu_device": gpu_name,
                    "peak_vram_mb": round(peak_vram_mb, 2),
                    "peak_system_ram_used_gb": peak_ram_used_gb,
                    "alloc_vram_after_release_mb": round(alloc_after_release_mb, 2),
                },
                "artifact_eligibility": "CLEAN_TRAINED_CHECKPOINT",
                "creation_timestamp": datetime.now(timezone.utc).replace(microsecond=0).isoformat(),
                "software_versions": {"torch": torch.__version__, "anomalib": hw["anomalib_version"]},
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
            verified_doc = run_reg.verify_and_load()
            completed_count = len(verified_doc["models"])

            post_avail_ram_gb, _ = get_system_ram_gb()
            cat_report = {
                "completed_out_of_15": f"{completed_count}/15",
                "category": cat,
                "training_image_count": cat_img_count,
                "model_id": model_id,
                "checkpoint_path": model_entry["checkpoint_path"],
                "checkpoint_sha256": ckpt_sha,
                "memory_bank_shape": list(mb_shape),
                "duration_seconds": cat_duration_s,
                "avail_ram_after_gb": round(post_avail_ram_gb, 3),
                "min_avail_ram_during_gb": round(min_avail_ram_gb, 3),
                "peak_system_ram_used_gb": peak_ram_used_gb,
                "peak_vram_mb": round(peak_vram_mb, 2),
                "alloc_vram_after_release_mb": round(alloc_after_release_mb, 2),
                "nvidia_smi_snapshot": smi_end,
                "checkpoint_saved": True,
                "registry_verified_count": len(verified_doc["models"]),
                "status": "COMPLETED",
            }
            resumed_reports.append(cat_report)
            print("CATEGORY_COMPLETED:", json.dumps(cat_report), flush=True)

            (output_dir / "training_summary_a1_resume_progress.json").write_text(
                json.dumps(
                    {
                        "experiment_id": spec.experiment_id,
                        "completed_count": completed_count,
                        "resumed_categories": resumed_reports,
                        "updated_at_utc": datetime.now(timezone.utc).replace(microsecond=0).isoformat(),
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )

        # Final 15/15 completeness verification across both prior + resumed runs
        final_doc = run_reg.verify_and_load()
        final_cats = {m["category"] for m in final_doc["models"]}
        if len(final_doc["models"]) != 15 or final_cats != set(MVTEC_CATEGORIES):
            raise PatchCoreA1RunnerError(
                f"Expected 15 unique MVTec categories, found {len(final_doc['models'])}: {sorted(final_cats)}"
            )
        if final_doc["thresholds"]:
            raise PatchCoreA1RunnerError("Threshold artifacts illegally present in A1 registry.")

        total_images = sum(int(m["training_provenance"]["training_images"]) for m in final_doc["models"])
        if total_images != 3629:
            raise PatchCoreA1RunnerError(f"Expected 3629 total A1 images across 15 categories, got {total_images}")

        prior_duration_s = round(
            sum(
                float(m["training_provenance"]["duration_seconds"])
                for m in final_doc["models"]
                if m["category"] in EXPECTED_COMPLETED_FIRST_FOUR
            ),
            2,
        )
        resumed_duration_s = round(time.perf_counter() - resume_start_ts, 2)
        summary_doc = {
            "status": "TRAINING_AND_RUN_REGISTRY_COMPLETE_ALL_15",
            "experiment_id": spec.experiment_id,
            "protocol": spec.protocol,
            "baseline_registry_sha256": baseline_sha,
            "config_sha256": cfg_sha,
            "manifest_sha256": spec.expected_manifest_sha256,
            "categories_completed": 15,
            "total_training_images": total_images,
            "original_four_preserved_untrained": list(EXPECTED_COMPLETED_FIRST_FOUR.keys()),
            "resumed_eleven_categories": list(APPROVED_REMAINING_ORDER),
            "prior_four_duration_seconds": prior_duration_s,
            "resumed_eleven_duration_seconds": resumed_duration_s,
            "combined_training_duration_seconds": round(
                sum(float(m["training_provenance"]["duration_seconds"]) for m in final_doc["models"]), 2
            ),
            "registered_thresholds_count": 0,
            "scalers_fitted_count": 0,
            "test_images_accessed": False,
            "run_registry_path": str(state["run_registry_path"]),
            "models": final_doc["models"],
        }
        (output_dir / "training_summary_a1.json").write_text(json.dumps(summary_doc, indent=2), encoding="utf-8")
        return summary_doc
    finally:
        gpu_lock.release()


def main() -> int:
    parser = argparse.ArgumentParser(description="Phase 6C Revision 4 PatchCore A1 Resume Runner (grid -> zipper)")
    parser.add_argument("--execute", action="store_true", help="Resume remaining 11 categories from grid.")
    args = parser.parse_args()
    print(json.dumps(run_patchcore_a1_resume_v4(execute=bool(args.execute)), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
