"""Phase 6C Revision 5 — Hardened YOLO11s Protocol B Execution Runner.

Resolves two Revision 2/4 defects while preserving Revision 2 & Revision 4 byte-identically:
  1. Uses Revision 5 collision-free materializer (`category__defect_class__source_image_id`).
  2. Fixes Revision 4's GPU-lock ordering deadlock using PatchCore A2's safe pattern:
       run_hardened_training_preflight(...) BEFORE SingleGPULock.acquire(...),
       followed by try / finally gpu_lock.release() (including SIGINT/SIGTERM cleanup).
"""

from __future__ import annotations

import argparse
import contextlib
import csv
import json
import os
import shutil
import signal
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterator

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
from experiments.csdei_v1.phase6C_revision4.yolo_protocol_b_runner_v4 import (
    ALLOWLIST_KEY,
    APPROVED_SEEDS,
    YoloProtocolBRunnerError,
    _verify_locked_config_and_lockfile,
    build_fresh_yolo11s_73_model_v4,
    build_yolo_explicit_kwargs_v4,
    build_yolo_protocol_b_dry_run_v4,
)
from experiments.csdei_v1.phase6C_revision5.non_destructive_materializer_v5 import (
    EXPECTED_REV2_MATERIALIZER_SHA256,
    MATERIALIZER_VERSION,
    REV2_MATERIALIZER_RELPATH,
    materialize_hardened_dataset_v5,
)
from scripts.registry.calibration import validate_finite_number
from scripts.registry.canonical_registry import sha256_file

RUNNER_VERSION = "phase6c_revision5.yolo_protocol_b_runner_v5"
EXPECTED_REV4_RUNNER_SHA256 = "afa92791c4a548f19b298c4d4a6d6d80446983300c78b8b6713403ff584c72af"


def _query_nvidia_smi_snapshot() -> dict[str, Any] | None:
    try:
        res = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=name,utilization.gpu,utilization.memory,memory.used,memory.free,memory.total,temperature.gpu,power.draw",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=10,
        )
        if res.returncode != 0 or not res.stdout.strip():
            return None
        parts = [p.strip() for p in res.stdout.strip().splitlines()[0].split(",")]
        if len(parts) < 8:
            return {"raw": res.stdout.strip()}
        return {
            "gpu_name": parts[0],
            "gpu_util_pct": float(parts[1]),
            "mem_util_pct": float(parts[2]),
            "vram_used_mib": float(parts[3]),
            "vram_free_mib": float(parts[4]),
            "vram_total_mib": float(parts[5]),
            "temp_c": float(parts[6]),
            "power_draw_w": float(parts[7]),
        }
    except Exception:
        return None


@contextlib.contextmanager
def _interrupt_safe_gpu_lock(gpu_lock: SingleGPULock, holder_id: str) -> Iterator[SingleGPULock]:
    """Acquire SingleGPULock atomically and guarantee release on return, exception, or SIGINT/SIGTERM."""
    gpu_lock.acquire(holder_id)
    prev_handlers: dict[int, Any] = {}

    def _on_signal(signum: int, _frame: Any) -> None:
        try:
            gpu_lock.release()
        finally:
            raise KeyboardInterrupt(f"Training interrupted by signal {signum}; GPU lock released.")

    for sig_name in ("SIGINT", "SIGTERM"):
        sig = getattr(signal, sig_name, None)
        if sig is not None:
            try:
                prev_handlers[sig] = signal.getsignal(sig)
                signal.signal(sig, _on_signal)
            except (ValueError, OSError):
                pass

    try:
        yield gpu_lock
    finally:
        for sig, prev in prev_handlers.items():
            try:
                signal.signal(sig, prev)
            except (ValueError, OSError):
                pass
        gpu_lock.release()


def _execute_with_safe_gpu_lock(
    *,
    preflight_fn: Callable[[], dict[str, Any]],
    gpu_lock_path: Path,
    holder_id: str,
    work_fn: Callable[[dict[str, Any]], dict[str, Any]],
) -> dict[str, Any]:
    """Enforce mandatory lock ordering: preflight (no lock) -> atomic lock -> work -> finally release."""
    preflight_info = preflight_fn()
    gpu_lock = SingleGPULock(gpu_lock_path)
    with _interrupt_safe_gpu_lock(gpu_lock, holder_id):
        if not gpu_lock_path.is_file():
            raise YoloProtocolBRunnerError(f"GPU lock missing after acquire: {gpu_lock_path}")
        return work_fn(preflight_info)


def _extract_epoch_stats(results_csv_path: Path) -> dict[str, Any]:
    if not results_csv_path.is_file():
        return {"epochs_completed": 0, "best_epoch": None, "best_epoch_metrics": None, "final_epoch_metrics": None}
    with results_csv_path.open("r", encoding="utf-8", newline="") as fh:
        raw_rows = list(csv.DictReader(fh))
    rows: list[dict[str, Any]] = []
    for r in raw_rows:
        cleaned = {k.strip(): (v.strip() if isinstance(v, str) else v) for k, v in r.items() if k is not None}
        if cleaned:
            rows.append(cleaned)
    if not rows:
        return {"epochs_completed": 0, "best_epoch": None, "best_epoch_metrics": None, "final_epoch_metrics": None}

    def _fitness(row: dict[str, Any]) -> float:
        m50 = float(row.get("metrics/mAP50(B)", 0.0) or 0.0)
        m50_95 = float(row.get("metrics/mAP50-95(B)", 0.0) or 0.0)
        return 0.1 * m50 + 0.9 * m50_95

    best_row = max(rows, key=_fitness)
    final_row = rows[-1]
    return {
        "epochs_completed": len(rows),
        "best_epoch": int(float(best_row["epoch"])),
        "best_epoch_metrics": best_row,
        "final_epoch_metrics": final_row,
    }


def build_yolo_protocol_b_dry_run_v5(
    *,
    seed: int = 42,
    project_root: Path = PROJECT_ROOT,
) -> dict[str, Any]:
    """Read-only dry run wrapping Revision 4 dry run plus Revision 5 materializer/lock metadata."""
    if seed != 42:
        raise YoloProtocolBRunnerError(
            f"Only Seed 42 is authorized in this session; seed={seed} is NOT authorized."
        )
    root = project_root.resolve()
    rev2_sha = sha256_file(root / REV2_MATERIALIZER_RELPATH)
    rev4_sha = sha256_file(root / "experiments/csdei_v1/phase6C_revision4/yolo_protocol_b_runner_v4.py")
    if rev2_sha != EXPECTED_REV2_MATERIALIZER_SHA256:
        raise YoloProtocolBRunnerError(f"Revision 2 materializer altered: {rev2_sha}")
    if rev4_sha != EXPECTED_REV4_RUNNER_SHA256:
        raise YoloProtocolBRunnerError(f"Revision 4 YOLO runner altered: {rev4_sha}")

    v4_dry = build_yolo_protocol_b_dry_run_v4(seed=seed, project_root=root)
    return {
        **v4_dry,
        "runner": RUNNER_VERSION,
        "materializer_version": MATERIALIZER_VERSION,
        "materializer_sha256": sha256_file(Path(__file__).resolve().parent / "non_destructive_materializer_v5.py"),
        "runner_v5_sha256": sha256_file(Path(__file__).resolve()),
        "rev2_preserved_sha256": rev2_sha,
        "rev4_preserved_sha256": rev4_sha,
        "lock_ordering": "PREFLIGHT_THEN_ATOMIC_LOCK_THEN_FINALLY_RELEASE",
    }


def run_yolo_protocol_b_v5(
    *,
    seed: int = 42,
    execute: bool = False,
    project_root: Path = PROJECT_ROOT,
    gpu_lock_path: Path = DEFAULT_GPU_LOCK_PATH,
) -> dict[str, Any]:
    """Authoritative Revision 5 YOLO11s Protocol B entry point with safe GPU lock ordering."""
    if not execute:
        return build_yolo_protocol_b_dry_run_v5(seed=seed, project_root=project_root)

    if seed not in APPROVED_SEEDS or seed != 42:
        raise YoloProtocolBRunnerError(
            f"Execution strictly restricted to seed=42; got seed={seed}."
        )

    root = project_root.resolve()
    spec = APPROVED_MATERIALIZATION_SPECS[ALLOWLIST_KEY]

    # Verify Revision 2 & Revision 4 files are untouched before running
    rev2_sha = sha256_file(root / REV2_MATERIALIZER_RELPATH)
    rev4_sha = sha256_file(root / "experiments/csdei_v1/phase6C_revision4/yolo_protocol_b_runner_v4.py")
    if rev2_sha != EXPECTED_REV2_MATERIALIZER_SHA256:
        raise YoloProtocolBRunnerError(f"Revision 2 materializer altered: {rev2_sha}")
    if rev4_sha != EXPECTED_REV4_RUNNER_SHA256:
        raise YoloProtocolBRunnerError(f"Revision 4 YOLO runner altered: {rev4_sha}")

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

    # H. Prepare per-experiment AppendOnlyRunRegistry (isolated seed-42 registry)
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

    # D -> G: Preflight BEFORE SingleGPULock.acquire() (fixes Revision 4 self-deadlock!)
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
            yolo_config_dir=yolo_cfg_dir,
            project_root=root,
        )
        # Real CUDA tensor operation check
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

        # I. Build fresh 73-class model from verified COCO yolo11s.pt initializer & train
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
        model = build_fresh_yolo11s_73_model_v4(
            initializer_ckpt_path=init_path,
            expected_initializer_sha256=cfg["initialization"]["primary_initializer_sha256"],
            names_73=names_73,
            seed=seed,
        )

        telemetry_samples: list[dict[str, Any]] = []

        def _on_fit_epoch_end(trainer: Any) -> None:
            av_ram, _ = get_system_ram_gb()
            sample = {
                "epoch": int(getattr(trainer, "epoch", -1)) + 1,
                "avail_ram_gb": round(av_ram, 3),
                "vram_allocated_mb": round(torch.cuda.memory_allocated(0) / (1024**2), 2),
                "vram_reserved_mb": round(torch.cuda.memory_reserved(0) / (1024**2), 2),
                "cpu_pct": psutil.cpu_percent(interval=None),
                "disk_free_gb": round(shutil.disk_usage(root).free / (1024**3), 2),
                "nvidia_smi": _query_nvidia_smi_snapshot(),
            }
            telemetry_samples.append(sample)

        model.add_callback("on_fit_epoch_end", _on_fit_epoch_end)

        train_kwargs = build_yolo_explicit_kwargs_v4(
            cfg, workspace_dir=workspace_dir, project_dir=project_dir, run_name=run_name, seed=seed
        )
        model.train(**train_kwargs)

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
                    "model_version": f"phase6c_rev5_seed{seed}",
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
            "rev2_preserved_sha256": rev2_sha,
            "rev4_preserved_sha256": rev4_sha,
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
                "min_avail_ram_during_gb": min((s["avail_ram_gb"] for s in telemetry_samples), default=round(avail_ram_after_gb, 3)),
                "peak_vram_allocated_mb": peak_vram_mb,
                "disk_before_gb": disk_before_gb,
                "disk_after_gb": disk_after_gb,
                "nvidia_smi_before": smi_before,
                "nvidia_smi_after": smi_after,
                "epoch_samples": telemetry_samples,
            },
            "test_split_accessed": False,
        }
        summary_path = run_dir / "training_summary_yolo_b_seed42.json"
        summary_path.write_text(json.dumps(summary_doc, indent=2), encoding="utf-8")
        return summary_doc

    return _execute_with_safe_gpu_lock(
        preflight_fn=_run_preflight,
        gpu_lock_path=gpu_lock_path,
        holder_id=f"{spec.experiment_id}:seed{seed}:pid{os.getpid()}",
        work_fn=_run_training,
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="Phase 6C Revision 5 YOLO11s Protocol B Runner")
    parser.add_argument("--seed", type=int, default=42, choices=[42])
    parser.add_argument("--execute", action="store_true", help="Run full Revision 5 hardened YOLO training.")
    args = parser.parse_args()
    print(json.dumps(run_yolo_protocol_b_v5(seed=args.seed, execute=bool(args.execute)), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
