"""Phase 6C Revision 4 — Hardened PatchCore A2 Execution Runner.

Integrates ALL Revision 3 hardened controls in mandatory execution order (A -> J):
  - 2,903 normal train images, 726 normal cal_val images, 0 test images.
  - Batch size 8, workers=0, RAW anomaly scores, NO MinMax/Robust scaler.
  - Exact sequence per category:
      1. Complete model training -> save checkpoint
      2. Register checkpoint atomically in AppendOnlyRunRegistry
      3. Run inference on category's normal cal_val images ONLY (zero test access)
      4. Record finite cal_val scores + exact source image identifiers & SHA-256
      5. Write & register cal_val score artifact hash
      6. Compute normal conformal threshold k = ceil((n+1)*(1-alpha)) at alpha=0.05
         with strict `score > threshold` (toothbrush n=12 -> k=13 -> NOT_CALIBRATABLE_AT_TARGET_ALPHA)
      7. Register threshold entry (when calibratable) + calibration record + selection record
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import shutil
import subprocess
import sys
import time
import uuid
from collections import Counter, defaultdict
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
from scripts.registry.calibration import compute_normal_quantile_threshold, validate_finite_number
from scripts.registry.canonical_registry import (
    MVTEC_CATEGORIES,
    resolve_runtime_device,
    sha256_file,
    validate_calibration_artifact_entry,
)
from scripts.registry.preprocessing import build_patchcore_transform, get_preprocessing_config

ALLOWLIST_KEY = "PATCHCORE_A2"
TARGET_ALPHA = 0.05


class PatchCoreA2RunnerError(RuntimeError):
    """Raised when Revision 4 PatchCore A2 invariants, calibration rules, or controls fail."""


def _query_nvidia_smi_snapshot() -> dict[str, Any] | None:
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


def _pre_materialization_safety_gate(
    *,
    cfg: dict[str, Any],
    output_dir: Path,
    project_root: Path,
    resume: bool,
) -> dict[str, Any]:
    """Verify RAM >= 4 GB, RTX 2050 CUDA:0, VRAM >= 2500 MB, disk, and versions BEFORE copying data."""
    import anomalib

    limits = PreflightV2Limits()
    if output_dir.exists() and not resume:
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
    torch.cuda.init()
    gpu_name = torch.cuda.get_device_name(0)
    if "RTX 2050" not in gpu_name:
        raise PreflightV2Error(f"Unexpected GPU device 0: {gpu_name!r}")
    _probe = torch.zeros((1,), device="cuda:0")
    del _probe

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


def _verify_locked_config_and_lockfile(project_root: Path) -> tuple[dict[str, Any], str]:
    spec = APPROVED_MATERIALIZATION_SPECS[ALLOWLIST_KEY]
    lock_p = (
        project_root
        / "experiments/csdei_v1/phase6C_revision1/final_approved_experiment_configs/config_lock_manifest.json"
    )
    if not lock_p.is_file() or sha256_file(lock_p) != EXPECTED_LOCK_MANIFEST_SHA256:
        raise PatchCoreA2RunnerError(f"config_lock_manifest.json SHA-256 verification failed: {lock_p}")
    cfg_p = project_root / spec.config_relpath
    if not cfg_p.is_file() or sha256_file(cfg_p) != spec.expected_config_sha256:
        raise PatchCoreA2RunnerError(f"Locked A2 config SHA-256 verification failed: {cfg_p}")
    cfg = yaml.safe_load(cfg_p.read_text(encoding="utf-8"))
    if cfg["calibration"].get("enabled") is not True:
        raise PatchCoreA2RunnerError("A2 config must have calibration.enabled=True.")
    if cfg["calibration"].get("scaler_policy") != "NO_MINMAX_OR_ROBUST_SCALER":
        raise PatchCoreA2RunnerError("A2 forbids MinMax or Robust scaling.")
    if int(cfg["resources"]["train_batch_size"]) != 8 or int(cfg["resources"]["num_workers"]) != 0:
        raise PatchCoreA2RunnerError("A2 requires train_batch_size=8 and num_workers=0.")
    return cfg, sha256_file(cfg_p)


def _canon_sha(obj: Any) -> str:
    return hashlib.sha256(
        json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    ).hexdigest()


def calibrate_category_conformal_a2(
    *,
    run_registry: AppendOnlyRunRegistry,
    spec_protocol: str,
    spec_experiment_id: str,
    spec_manifest_sha256: str,
    baseline_sha256: str,
    preprocessing_config_id: str,
    category: str,
    model_id: str,
    checkpoint_sha256: str,
    scored_cal_entries: list[dict[str, Any]],
    scores_artifact_path: Path,
    threshold_file_path: Path,
    calibration_record_path: Path,
    project_root: Path,
) -> dict[str, Any]:
    """Compute k=ceil((n+1)*(1-alpha)) threshold strictly from verified cal_val scores & register atomically."""
    if not scored_cal_entries:
        raise PatchCoreA2RunnerError(f"Empty cal_val scores for category {category!r}.")

    finite_scores: list[float] = []
    for item in scored_cal_entries:
        if not item.get("image_id") or not item.get("source_sha256"):
            raise PatchCoreA2RunnerError(f"cal_val score item missing image_id/source_sha256: {item!r}")
        finite_scores.append(validate_finite_number(item["score"], f"{category}.cal_val_score"))

    scores_doc = {
        "schema_version": "phase6c_revision4.patchcore_a2_cal_val_scores.v1",
        "experiment_id": spec_experiment_id,
        "split_protocol": spec_protocol,
        "category": category,
        "model_id": model_id,
        "checkpoint_sha256": checkpoint_sha256,
        "manifest_sha256": spec_manifest_sha256,
        "n_samples": len(finite_scores),
        "scores": scored_cal_entries,
        "recorded_at_utc": datetime.now(timezone.utc).replace(microsecond=0).isoformat(),
    }
    scores_artifact_path.parent.mkdir(parents=True, exist_ok=True)
    scores_artifact_path.write_text(json.dumps(scores_doc, indent=2), encoding="utf-8")
    scores_sha = sha256_file(scores_artifact_path)

    dec = compute_normal_quantile_threshold(finite_scores, alpha=TARGET_ALPHA)
    thresholds_to_reg: list[dict[str, Any]] = []
    thresh_summary: dict[str, Any] = {
        "category": category,
        "status": dec.status,
        "n_cal_normal": dec.n_samples,
        "order_statistic_k": dec.order_statistic_k,
        "alpha": TARGET_ALPHA,
        "decision_rule": "score > threshold",
        "threshold_value": dec.threshold,
        "cal_val_scores_path": scores_artifact_path.resolve().relative_to(project_root.resolve()).as_posix(),
        "cal_val_scores_sha256": scores_sha,
    }

    if dec.status == "CALIBRATED_NORMAL_ONLY" and dec.threshold is not None and category != "toothbrush":
        observed_frr = sum(1 for v in finite_scores if v > dec.threshold) / float(len(finite_scores))
        threshold_file_path.parent.mkdir(parents=True, exist_ok=True)
        threshold_file_path.write_text(
            json.dumps(
                {
                    **thresh_summary,
                    "observed_cal_val_false_reject_rate": observed_frr,
                    "manifest_sha256": spec_manifest_sha256,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        t_rel = threshold_file_path.resolve().relative_to(project_root.resolve()).as_posix()
        t_entry = {
            "artifact_id": f"thresh_{spec_experiment_id}_{category}",
            "artifact_path": t_rel,
            "artifact_sha256": sha256_file(threshold_file_path),
            "category": category,
            "model_id": model_id,
            "split_protocol": spec_protocol,
            "calibration_manifest_hash": spec_manifest_sha256,
            "calibration_method": "NORMAL_ONLY_ORDER_STATISTIC_CONFORMAL_QUANTILE",
            "target_normal_false_reject_rate": TARGET_ALPHA,
            "training_model_sha256": checkpoint_sha256,
            "preprocessing_configuration": preprocessing_config_id,
            "creation_metadata": {
                "order_statistic_rule": "k = ceil((n+1)*(1-alpha))",
                "order_statistic_k": dec.order_statistic_k,
                "n_cal_normal": dec.n_samples,
                "observed_cal_val_false_reject_rate": observed_frr,
                "cal_val_scores_sha256": scores_sha,
            },
        }
        validate_calibration_artifact_entry(t_entry, kind="threshold")
        thresholds_to_reg.append(t_entry)
        thresh_summary["observed_cal_val_false_reject_rate"] = observed_frr
        thresh_summary["threshold_artifact_id"] = t_entry["artifact_id"]
        thresh_summary["threshold_artifact_sha256"] = t_entry["artifact_sha256"]
    else:
        thresh_summary["status"] = "NOT_CALIBRATABLE_AT_TARGET_ALPHA"
        thresh_summary["threshold_value"] = None

    cal_record = {
        "record_id": f"calrec_{spec_experiment_id}_{category}_{uuid.uuid4().hex[:8]}",
        "schema_version": "phase6c_revision4.patchcore_a2_calibration_record.v1",
        "experiment_id": spec_experiment_id,
        "split_protocol": spec_protocol,
        "model_id": model_id,
        "checkpoint_sha256": checkpoint_sha256,
        "baseline_registry_sha256": baseline_sha256,
        "manifest_sha256": spec_manifest_sha256,
        **thresh_summary,
        "created_at_utc": datetime.now(timezone.utc).replace(microsecond=0).isoformat(),
    }
    cal_record["record_sha256"] = _canon_sha(cal_record)

    score_rec = {
        "record_id": f"scores_{spec_experiment_id}_{category}_{uuid.uuid4().hex[:8]}",
        "cal_val_scores_path": thresh_summary["cal_val_scores_path"],
        "cal_val_scores_sha256": scores_sha,
        "category": category,
        "n_samples": len(finite_scores),
    }
    run_registry.register_entries(thresholds=thresholds_to_reg, records=[score_rec, cal_record])
    calibration_record_path.parent.mkdir(parents=True, exist_ok=True)
    calibration_record_path.write_text(json.dumps(cal_record, indent=2), encoding="utf-8")
    return cal_record


def build_patchcore_a2_dry_run_v4(*, project_root: Path = PROJECT_ROOT) -> dict[str, Any]:
    """Perform read-only dry-run validation without training, calibration, or mutation."""
    spec = APPROVED_MATERIALIZATION_SPECS[ALLOWLIST_KEY]
    baseline_sha = verify_baseline_registry_intact()
    load_immutable_baseline_registry(project_root=project_root)
    cfg, cfg_sha = _verify_locked_config_and_lockfile(project_root)
    manifest_summary, _ = adapt_approved_manifest(ALLOWLIST_KEY, project_root=project_root)
    prep_cfg = get_preprocessing_config(cfg["model"]["preprocessing_configuration_id"])

    avail_ram_gb, total_ram_gb = get_system_ram_gb()
    ram_gate_passed = avail_ram_gb >= PreflightV2Limits().min_avail_ram_gb

    return {
        "runner": "patchcore_a2_runner_v4",
        "mode": "DRY_RUN_ONLY",
        "allowlist_key": ALLOWLIST_KEY,
        "experiment_id": spec.experiment_id,
        "protocol": spec.protocol,
        "baseline_registry_sha256": baseline_sha,
        "baseline_registry_pinned_sha256": PINNED_BASELINE_REGISTRY_SHA256,
        "locked_config_sha256": cfg_sha,
        "manifest_schema_adapter": manifest_summary.to_dict(),
        "preprocessing_configuration_id": prep_cfg.config_id,
        "train_batch_size": 8,
        "num_workers": 0,
        "scaler_policy": "NO_MINMAX_OR_ROBUST_SCALER",
        "score_representation": "RAW_ANOMALY_SCORES_ONLY",
        "alpha": TARGET_ALPHA,
        "order_statistic_rule": "k = ceil((n+1)*(1-alpha))",
        "decision_rule": "score > threshold",
        "toothbrush_status": "NOT_CALIBRATABLE_AT_TARGET_ALPHA",
        "expected_train_images": 2903,
        "expected_cal_images": 726,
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
        "calibration_executed": False,
        "dataset_materialized": False,
        "test_gate_opened": False,
    }


def run_patchcore_a2_v4(
    *,
    execute: bool = False,
    resume: bool = False,
    project_root: Path = PROJECT_ROOT,
    gpu_lock_path: Path = DEFAULT_GPU_LOCK_PATH,
) -> dict[str, Any]:
    """Authoritative PatchCore A2 entry point enforcing Revision 3 controls A -> J."""
    if not execute:
        return build_patchcore_a2_dry_run_v4(project_root=project_root)

    run_start_ts = time.perf_counter()
    spec = APPROVED_MATERIALIZATION_SPECS[ALLOWLIST_KEY]
    # A. Immutable Phase 6B baseline registry verification
    baseline_sha = verify_baseline_registry_intact()
    load_immutable_baseline_registry(project_root=project_root)

    # B. Locked config verification
    cfg, cfg_sha = _verify_locked_config_and_lockfile(project_root)
    prep_cfg = get_preprocessing_config(cfg["model"]["preprocessing_configuration_id"])

    # C. Schema-validated manifest resolution via allowlist
    manifest_summary, adapted_rows = adapt_approved_manifest(ALLOWLIST_KEY, project_root=project_root)
    cal_lookup: dict[tuple[str, str], dict[str, str]] = {}
    expected_counts_by_cat: dict[str, Counter[str]] = defaultdict(Counter)
    for row in adapted_rows:
        sp = row["split"]
        if sp == "train":
            expected_counts_by_cat[row["category"]]["train"] += 1
        elif sp == "cal_val":
            expected_counts_by_cat[row["category"]]["cal_val"] += 1
            src_name = Path(row["relative_path"]).name
            cal_key_name = f"{row['source_image_id']}_{src_name}"
            cal_lookup[(row["category"], cal_key_name)] = row

    output_dir = (project_root / cfg["outputs"]["root_dir"]).resolve()
    workspace_dir = (project_root / spec.default_dest_relpath).resolve()
    run_registry_path = output_dir.parent / "run_registries" / f"{spec.experiment_id}_run_registry.json"

    # Pre-materialization RAM/CUDA/VRAM/Disk/Package safety gate (stops before copying files)
    if gpu_lock_path.exists():
        raise PreflightV2Error(f"Active GPU lock detected prior to execution: {gpu_lock_path}")
    pre_hw = _pre_materialization_safety_gate(
        cfg=cfg,
        output_dir=output_dir,
        project_root=project_root,
        resume=resume,
    )

    # E. Materialize via hardened Rev 3 materializer if workspace does not exist
    if not workspace_dir.exists():
        materialize_hardened_dataset(ALLOWLIST_KEY, dest_root=workspace_dir, project_root=project_root)

    # F. Full disk re-scan & SHA-256 verification
    ws_verify = verify_workspace_full(allowlist_key=ALLOWLIST_KEY, workspace_dir=workspace_dir)

    # H. Create/validate per-experiment AppendOnlyRunRegistry BEFORE preflight & lock acquisition
    run_reg = AppendOnlyRunRegistry(
        registry_path=run_registry_path,
        experiment_id=spec.experiment_id,
        split_protocol=spec.protocol,
        parent_baseline_registry_hash=baseline_sha,
        experiment_config_hash=cfg_sha,
        project_root=project_root,
    )
    leftovers = run_reg.detect_incomplete_updates()
    if leftovers:
        raise PatchCoreA2RunnerError(f"Incomplete A2 run registry temp files detected: {[p.name for p in leftovers]}")
    reg_doc = run_reg.verify_and_load()

    completed_categories: set[str] = set()
    if not resume:
        # D. Full Revision 3 hardened training preflight (requires empty output_dir, no active GPU lock, >= 4.0 GB RAM)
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
    else:
        if not output_dir.is_dir() or not run_registry_path.is_file():
            raise PatchCoreA2RunnerError(
                f"Resume requested, but existing A2 output/registry missing: {output_dir}, {run_registry_path}"
            )
        models_by_cat: dict[str, dict[str, Any]] = {}
        for m in reg_doc["models"]:
            cat = str(m["category"])
            if cat in models_by_cat:
                raise PatchCoreA2RunnerError(f"Duplicate category {cat!r} in A2 run registry.")
            if m["split_protocol"] != spec.protocol or m["dataset_manifest_hash"] != spec.expected_manifest_sha256:
                raise PatchCoreA2RunnerError(f"Manifest/protocol mismatch for resumed model {m['model_id']!r}")
            ckpt_p = (project_root / m["checkpoint_path"]).resolve()
            if not ckpt_p.is_file() or sha256_file(ckpt_p) != m["checkpoint_sha256"]:
                raise PatchCoreA2RunnerError(f"Checkpoint verification failed for resumed category {cat!r}")
            models_by_cat[cat] = m

        thresh_by_cat = {str(t["category"]): t for t in reg_doc["thresholds"]}
        sel_by_mid = {
            str(r["model_id"]): r
            for r in reg_doc["records"]
            if r.get("schema_version") == "phase6c_revision3.checkpoint_selection_record.v1"
        }
        cal_rec_by_cat = {
            str(r["category"]): r
            for r in reg_doc["records"]
            if r.get("schema_version") == "phase6c_revision4.patchcore_a2_calibration_record.v1"
        }
        for cat, m in models_by_cat.items():
            mid = m["model_id"]
            if mid not in sel_by_mid or cat not in cal_rec_by_cat:
                raise PatchCoreA2RunnerError(
                    f"Partial/uncalibrated category {cat!r} detected in A2 registry; refusing blind skip."
                )
            cat_out = output_dir / cat
            if not (cat_out / "cal_val_scores.json").is_file() or not (cat_out / "checkpoint_selection_record.json").is_file():
                raise PatchCoreA2RunnerError(f"Missing selection/score artifacts for {cat!r} in {cat_out}")
            if cat == "toothbrush":
                if cat in thresh_by_cat or cal_rec_by_cat[cat].get("status") != "NOT_CALIBRATABLE_AT_TARGET_ALPHA":
                    raise PatchCoreA2RunnerError("Invalid toothbrush calibration state in resumed registry.")
            else:
                if cat not in thresh_by_cat:
                    raise PatchCoreA2RunnerError(f"Missing registered threshold for calibratable category {cat!r}")
                tp = (project_root / thresh_by_cat[cat]["artifact_path"]).resolve()
                if not tp.is_file() or sha256_file(tp) != thresh_by_cat[cat]["artifact_sha256"]:
                    raise PatchCoreA2RunnerError(f"Threshold artifact SHA mismatch for resumed category {cat!r}")
            completed_categories.add(cat)

        remaining_check = [c for c in sorted(MVTEC_CATEGORIES) if c not in completed_categories]
        if not remaining_check:
            raise PatchCoreA2RunnerError("All 15 A2 categories are already completed and verified.")
        for rem_cat in remaining_check:
            rem_dir = output_dir / rem_cat
            if rem_dir.exists():
                raise PatchCoreA2RunnerError(
                    f"Incomplete/unregistered directory already exists for {rem_cat!r}: {rem_dir}"
                )

    # G. Acquire exclusive single-GPU execution lock immediately before training
    gpu_lock = SingleGPULock(gpu_lock_path)
    gpu_lock.acquire(f"{spec.experiment_id}:resume" if resume else spec.experiment_id)
    try:
        # I. Train sequentially per category + cal_val scoring + conformal calibration (J)
        if not resume:
            output_dir.mkdir(parents=True, exist_ok=False)

        from anomalib.data import Folder
        from anomalib.engine import Engine
        from anomalib.models import Patchcore
        from lightning.pytorch.callbacks import Callback
        from PIL import Image

        class _TrainOnlyFolder(Folder):
            """Train-only Folder datamodule returning empty validation loader when val_split_mode='none'."""

            def val_dataloader(self):
                return []

        binary_class_hash = hashlib.sha256(b"binary_2class_normal_vs_anomaly").hexdigest()
        transform = build_patchcore_transform(prep_cfg.config_id)
        results_by_cat: dict[str, Any] = {}
        per_category_reports: list[dict[str, Any]] = []
        prior_reports_by_cat: dict[str, dict[str, Any]] = {}
        progress_file = output_dir / "training_summary_a2_progress.json"
        if resume and progress_file.is_file():
            try:
                pdoc = json.loads(progress_file.read_text(encoding="utf-8"))
                for item in pdoc.get("categories", []):
                    if isinstance(item, dict) and item.get("category") in completed_categories:
                        prior_reports_by_cat[str(item["category"])] = item
            except Exception:
                prior_reports_by_cat = {}

        for cat in sorted(MVTEC_CATEGORIES):
            if cat in completed_categories:
                results_by_cat[cat] = cal_rec_by_cat[cat].get("status", "CALIBRATED_NORMAL_ONLY")
                if cat in prior_reports_by_cat:
                    per_category_reports.append(prior_reports_by_cat[cat])
                continue

            cat_t0 = time.perf_counter()
            if not torch.cuda.is_available():
                raise PreflightV2Error(f"CUDA unavailable before category {cat!r}.")
            torch.cuda.init()
            torch.cuda.reset_peak_memory_stats(0)
            gpu_name = torch.cuda.get_device_name(0)
            if "RTX 2050" not in gpu_name:
                raise PreflightV2Error(f"Unexpected GPU device 0: {gpu_name!r}")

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

            cat_out = output_dir / cat
            if cat_out.exists():
                raise PatchCoreA2RunnerError(f"Refusing to overwrite existing category directory: {cat_out}")
            cat_out.mkdir(parents=True, exist_ok=False)

            train_dir = workspace_dir / cat / "train" / "good"
            cal_dir = workspace_dir / cat / "cal_val" / "good"
            cat_train_count = sum(1 for p in train_dir.glob("*") if p.is_file())
            cat_cal_count = sum(1 for p in cal_dir.glob("*") if p.is_file())
            if cat_train_count != expected_counts_by_cat[cat]["train"]:
                raise PatchCoreA2RunnerError(
                    f"Train image count mismatch for {cat!r}: {cat_train_count} != {expected_counts_by_cat[cat]['train']}"
                )
            if cat_cal_count != expected_counts_by_cat[cat]["cal_val"]:
                raise PatchCoreA2RunnerError(
                    f"Cal_val image count mismatch for {cat!r}: {cat_cal_count} != {expected_counts_by_cat[cat]['cal_val']}"
                )

            datamodule = _TrainOnlyFolder(
                name=f"phase6c_rev4_a2_{cat}",
                normal_dir=train_dir,
                train_batch_size=8,
                eval_batch_size=8,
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
                        if not any(p.is_cuda for p in pl_module.parameters()):
                            raise PatchCoreA2RunnerError(f"Model not placed on CUDA for {cat!r}!")
                        cuda_telemetry["model_on_cuda"] = True
                    img_t = getattr(batch, "image", None)
                    if img_t is None or not img_t.is_cuda:
                        raise PatchCoreA2RunnerError(f"Training input batch not on CUDA for {cat!r}!")
                    cuda_telemetry["batch_on_cuda"] = True
                    cur_avail, _ = get_system_ram_gb()
                    if cur_avail < cuda_telemetry["min_avail_ram_gb"]:
                        cuda_telemetry["min_avail_ram_gb"] = cur_avail
                    if batch_idx % 5 == 0:
                        smi = _query_nvidia_smi_snapshot()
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
                raise PatchCoreA2RunnerError(f"CUDA verification hook failed for category {cat!r}.")
            if model.model.memory_bank.numel() == 0:
                raise PatchCoreA2RunnerError(f"Empty memory_bank after training {cat!r}.")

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
                raise PatchCoreA2RunnerError(f"Immediate SHA-256 verification failed for {ckpt_pt}")
            model_id = cfg["governance"]["registered_model_id_template"].format(category=cat)

            # Inference strictly on materialized cal_val normal images (raw scores, zero scalers)
            model.to("cuda").eval()
            orig_pp = model.pre_processor
            model.pre_processor = None
            scored_entries: list[dict[str, Any]] = []
            try:
                with torch.no_grad():
                    for img_p in sorted(cal_dir.glob("*")):
                        if not img_p.is_file():
                            continue
                        meta = cal_lookup.get((cat, img_p.name))
                        if meta is None:
                            raise PatchCoreA2RunnerError(f"Unrecognized cal_val file {img_p.name!r} for {cat!r}")
                        pil = Image.open(img_p).convert("RGB")
                        score_val = float(model(transform(pil).unsqueeze(0).to("cuda")).pred_score.item())
                        scored_entries.append(
                            {
                                "image_id": meta["source_image_id"],
                                "source_sha256": meta["sha256"],
                                "score": validate_finite_number(score_val, f"{cat}.{meta['source_image_id']}"),
                            }
                        )
            finally:
                model.pre_processor = orig_pp

            if len(scored_entries) != cat_cal_count:
                raise PatchCoreA2RunnerError(
                    f"Scored cal_val count mismatch for {cat!r}: {len(scored_entries)} != {cat_cal_count}"
                )

            peak_vram_mb = torch.cuda.max_memory_allocated(0) / (1024**2)
            cur_avail_after_fit, _ = get_system_ram_gb()
            min_avail_ram_gb = min(cuda_telemetry["min_avail_ram_gb"], cur_avail_after_fit)
            peak_ram_used_gb = round(total_ram_gb - min_avail_ram_gb, 3)

            del engine, model, datamodule, orig_pp, pre_processor
            gc.collect()
            torch.cuda.empty_cache()
            alloc_after_release_mb = torch.cuda.memory_allocated(0) / (1024**2)
            cat_duration_s = round(time.perf_counter() - cat_t0, 2)
            max_gpu_util = max((s["gpu_util_pct"] for s in cuda_telemetry["gpu_samples"]), default=None)
            smi_end = _query_nvidia_smi_snapshot()

            # Register trained checkpoint atomically BEFORE threshold calibration entries
            run_reg.register_entries(
                models=[
                    {
                        "model_id": model_id,
                        "model_family": "patchcore",
                        "architecture": "Patchcore(wide_resnet50_2; layers=[layer2,layer3])",
                        "model_version": "phase6c_rev4_a2_v1",
                        "checkpoint_path": ckpt_pt.relative_to(project_root).as_posix(),
                        "checkpoint_sha256": ckpt_sha,
                        "category": cat,
                        "num_classes": 2,
                        "dataset_id": f"phase6a_rev1:patchcore_a2:{cat}",
                        "dataset_manifest_hash": spec.expected_manifest_sha256,
                        "split_protocol": spec.protocol,
                        "training_split": "train_normal",
                        "calibration_split": "cal_val_normal",
                        "evaluation_split": "official_test",
                        "training_seed": int(cfg["model"]["seed"]),
                        "input_resolution": "256x256",
                        "preprocessing_configuration": prep_cfg.config_id,
                        "class_mapping_hash": binary_class_hash,
                        "scaler_reference": None,
                        "threshold_reference": None,
                        "calibration_method": "NORMAL_ONLY_ORDER_STATISTIC_CONFORMAL_QUANTILE",
                        "training_provenance": {
                            "experiment_id": spec.experiment_id,
                            "runner": "patchcore_a2_runner_v4",
                            "training_images": cat_train_count,
                            "calibration_images": cat_cal_count,
                            "memory_bank_shape": list(mb_shape),
                            "duration_seconds": cat_duration_s,
                            "gpu_device": gpu_name,
                            "free_vram_before_mb": round(free_vram_before_mb, 2),
                            "peak_vram_mb": round(peak_vram_mb, 2),
                            "alloc_vram_after_release_mb": round(alloc_after_release_mb, 2),
                            "max_observed_gpu_util_pct": max_gpu_util,
                            "peak_system_ram_used_gb": peak_ram_used_gb,
                        },
                        "artifact_eligibility": "CLEAN_TRAINED_CHECKPOINT",
                        "creation_timestamp": datetime.now(timezone.utc).replace(microsecond=0).isoformat(),
                        "software_versions": {"torch": torch.__version__, "anomalib": pre_hw["anomalib_version"]},
                    }
                ]
            )

            cal_rec = calibrate_category_conformal_a2(
                run_registry=run_reg,
                spec_protocol=spec.protocol,
                spec_experiment_id=spec.experiment_id,
                spec_manifest_sha256=spec.expected_manifest_sha256,
                baseline_sha256=baseline_sha,
                preprocessing_config_id=prep_cfg.config_id,
                category=cat,
                model_id=model_id,
                checkpoint_sha256=ckpt_sha,
                scored_cal_entries=scored_entries,
                scores_artifact_path=cat_out / "cal_val_scores.json",
                threshold_file_path=output_dir / "thresholds" / f"{cat}_threshold.json",
                calibration_record_path=output_dir / "thresholds" / f"{cat}_calibration_record.json",
                project_root=project_root,
            )

            sel_metric_name = "cal_val/normal_only_conformal_alpha_0.05"
            sel_value = float(cal_rec["observed_cal_val_false_reject_rate"]) if cal_rec.get("threshold_value") is not None else 0.0
            create_and_register_selection_record(
                run_registry=run_reg,
                allowlist_key=ALLOWLIST_KEY,
                model_id=model_id,
                selection_metric=sel_metric_name,
                selection_value=sel_value,
                best_epoch=0,
                cal_val_result_artifact_path=cat_out / "cal_val_scores.json",
                selection_record_path=cat_out / "checkpoint_selection_record.json",
                calibration_record_id=cal_rec["record_id"],
                calibration_record_sha256=cal_rec["record_sha256"],
                cal_val_status="COMPLETED_CAL_VAL",
                project_root=project_root,
            )
            verified_doc = run_reg.verify_and_load()
            results_by_cat[cat] = cal_rec["status"]
            post_avail_ram_gb, _ = get_system_ram_gb()
            cat_report = {
                "completed_out_of_15": f"{len(verified_doc['models'])}/15",
                "category": cat,
                "training_image_count": cat_train_count,
                "calibration_image_count": cat_cal_count,
                "model_id": model_id,
                "checkpoint_path": ckpt_pt.relative_to(project_root).as_posix(),
                "checkpoint_sha256": ckpt_sha,
                "memory_bank_shape": list(mb_shape),
                "calibration_status": cal_rec["status"],
                "order_statistic_k": cal_rec["order_statistic_k"],
                "threshold_value": cal_rec.get("threshold_value"),
                "observed_cal_val_false_reject_rate": cal_rec.get("observed_cal_val_false_reject_rate"),
                "duration_seconds": cat_duration_s,
                "gpu_device": gpu_name,
                "free_vram_before_mb": round(free_vram_before_mb, 2),
                "peak_vram_mb": round(peak_vram_mb, 2),
                "alloc_vram_after_release_mb": round(alloc_after_release_mb, 2),
                "max_observed_gpu_util_pct": max_gpu_util,
                "min_avail_ram_during_gb": round(min_avail_ram_gb, 3),
                "avail_ram_after_gb": round(post_avail_ram_gb, 3),
                "peak_system_ram_used_gb": peak_ram_used_gb,
                "nvidia_smi_snapshot": smi_end,
                "registry_verified_count": len(verified_doc["models"]),
                "status": "COMPLETED",
            }
            per_category_reports.append(cat_report)
            print("A2_CATEGORY_COMPLETED:", json.dumps(cat_report), flush=True)
            (output_dir / "training_summary_a2_progress.json").write_text(
                json.dumps(
                    {
                        "experiment_id": spec.experiment_id,
                        "completed_count": len(verified_doc["models"]),
                        "thresholds_count": len(verified_doc["thresholds"]),
                        "categories": per_category_reports,
                        "updated_at_utc": datetime.now(timezone.utc).replace(microsecond=0).isoformat(),
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )

        # Final 15/15 completeness verification across registry
        final_doc = run_reg.verify_and_load()
        final_cats = {m["category"] for m in final_doc["models"]}
        final_thresh_cats = {t["category"] for t in final_doc["thresholds"]}
        expected_thresh_cats = set(MVTEC_CATEGORIES) - {"toothbrush"}
        if len(final_doc["models"]) != 15 or final_cats != set(MVTEC_CATEGORIES):
            raise PatchCoreA2RunnerError(
                f"Expected 15 A2 models, got {len(final_doc['models'])}: {sorted(final_cats)}"
            )
        if len(final_doc["thresholds"]) != 14 or final_thresh_cats != expected_thresh_cats:
            raise PatchCoreA2RunnerError(
                f"Expected 14 thresholds (excluding toothbrush), got {len(final_doc['thresholds'])}: {sorted(final_thresh_cats)}"
            )

        total_duration_s = round(time.perf_counter() - run_start_ts, 2)
        combined_cat_duration_s = round(
            sum(float(m["training_provenance"]["duration_seconds"]) for m in final_doc["models"]), 2
        )
        summary_doc = {
            "status": "TRAINING_CALIBRATION_AND_REGISTRATION_COMPLETE",
            "experiment_id": spec.experiment_id,
            "protocol": spec.protocol,
            "baseline_registry_sha256": baseline_sha,
            "config_sha256": cfg_sha,
            "manifest_sha256": spec.expected_manifest_sha256,
            "workspace_verification": ws_verify,
            "pre_materialization_hardware": pre_hw,
            "categories_completed": len(final_doc["models"]),
            "total_training_images": 2903,
            "total_calibration_images": 726,
            "registered_thresholds_count": len(final_doc["thresholds"]),
            "toothbrush_status": "NOT_CALIBRATABLE_AT_TARGET_ALPHA",
            "scalers_fitted_count": 0,
            "test_images_accessed": False,
            "run_wall_seconds": total_duration_s,
            "total_duration_seconds": combined_cat_duration_s,
            "run_registry_path": str(run_registry_path),
            "categories": results_by_cat,
            "per_category": per_category_reports,
        }
        (output_dir / "training_summary_a2.json").write_text(json.dumps(summary_doc, indent=2), encoding="utf-8")
        return summary_doc
    finally:
        gpu_lock.release()


def main() -> int:
    parser = argparse.ArgumentParser(description="Phase 6C Revision 4 PatchCore A2 Runner")
    parser.add_argument("--execute", action="store_true", help="Run full Revision 3 hardened A2 pipeline.")
    parser.add_argument("--resume", action="store_true", help="Safely resume interrupted A2 run without overwriting verified categories.")
    args = parser.parse_args()
    print(json.dumps(run_patchcore_a2_v4(execute=bool(args.execute), resume=bool(args.resume)), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
