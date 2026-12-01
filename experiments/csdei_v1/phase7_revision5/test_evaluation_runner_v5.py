"""Phase 7 Revision 5 — Unified Sealed Final-Test Evaluation Runner.

Replaces `test_evaluation_runner_v4.py`'s dry-run-only gap without touching Revision 4.
Enforces:
  - Verification of Phase 7 freeze manifests, frozen checkpoints, 14 registered A2 thresholds,
    run registries, config lock manifest, unchanged Revision 4 runner, and Phase 6B baseline.
  - Strict separation of YOLO Protocol B (object detection, 484 test images) vs PatchCore A1
    (threshold-free official MVTec test, 1,725 images) vs PatchCore A2 (conformal alpha=0.05 on
    14 calibrated categories + toothbrush threshold-free only, 1,725 images).
  - Read-only dry-run mode (default without `--execute`): verifies readiness with ZERO real test access.
  - Explicit human-authorized `--execute` workflow gated behind `Revision5HardenedTestGate`,
    `HardenedTestLedger`, and `SingleGPULock` + RTX 2050 / >=4.00 GB RAM / >=2,500 MB VRAM preflight.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from experiments.csdei_v1.phase6C_revision2.non_destructive_materializer_v2 import APPROVED_MATERIALIZATION_SPECS
from experiments.csdei_v1.phase6C_revision3.append_run_registry import AppendOnlyRunRegistry
from experiments.csdei_v1.phase6C_revision3.hardened_test_gate import HardenedTestGateError
from experiments.csdei_v1.phase6C_revision3.hardened_test_ledger import HardenedTestLedger
from experiments.csdei_v1.phase6C_revision3.hardened_training_preflight import (
    DEFAULT_GPU_LOCK_PATH,
    PreflightV2Error,
    PreflightV2Limits,
    get_system_ram_gb,
)
from experiments.csdei_v1.phase6C_revision4.approved_manifest_schema_adapter import adapt_approved_manifest
from experiments.csdei_v1.phase6C_revision5.yolo_protocol_b_runner_v5 import _execute_with_safe_gpu_lock
from experiments.csdei_v1.phase7_revision5.frozen_manifest_loader import (
    RESEARCH_DISCLOSURES,
    build_evaluation_config_manifest,
    load_and_verify_freeze_manifests,
)
from experiments.csdei_v1.phase7_revision5.hardened_test_staging_v5 import Revision5HardenedTestGate
from experiments.csdei_v1.phase7_revision5.patchcore_test_evaluator_v5 import evaluate_patchcore_protocol_v5
from experiments.csdei_v1.phase7_revision5.yolo_test_evaluator_v5 import evaluate_yolo_multi_seed_v5
from scripts.registry.canonical_registry import RegistryIntegrityError, sha256_file

RUNNER_VERSION = "phase7_revision5.test_evaluation_runner_v5"
DEFAULT_SEALED_GATE_DIR = PROJECT_ROOT / "experiments" / "csdei_v1" / "phase6C_runs" / "sealed_test_gate"


class TestEvaluationRunnerV5Error(RegistryIntegrityError):
    """Raised on unauthorized test execution, hardware gate failure, or integrity violation."""


def _default_ledger(gate_dir: Path) -> HardenedTestLedger:
    return HardenedTestLedger(
        ledger_path=gate_dir / "hardened_test_ledger.jsonl",
        anchor_path=gate_dir / "audit_anchor.json",
        key_path=gate_dir / "ledger_hmac.key",
    )


def _check_hardware_preflight(
    *,
    project_root: Path,
    gpu_lock_path: Path,
    limits: PreflightV2Limits = PreflightV2Limits(),
) -> dict[str, Any]:
    if gpu_lock_path.exists():
        raise PreflightV2Error(f"Active GPU lock detected: {gpu_lock_path}")
    if sys.version_info[:2] != (3, 12):
        raise PreflightV2Error(f"Python 3.12 required, got {sys.version.split()[0]}")

    avail_ram_gb, total_ram_gb = get_system_ram_gb()
    if total_ram_gb < limits.min_total_ram_gb:
        raise PreflightV2Error(f"Total RAM {total_ram_gb:.2f} GB < {limits.min_total_ram_gb:.2f} GB.")
    if avail_ram_gb < limits.min_avail_ram_gb:
        raise PreflightV2Error(f"Insufficient available RAM: {avail_ram_gb:.2f} GB < {limits.min_avail_ram_gb:.2f} GB.")

    if not torch.cuda.is_available():
        raise PreflightV2Error("CUDA unavailable; silent CPU fallback prohibited.")
    gpu_name = torch.cuda.get_device_name(0)
    if "RTX 2050" not in gpu_name:
        raise PreflightV2Error(f"Expected RTX 2050, detected {gpu_name!r}")
    free_vram_mb = torch.cuda.mem_get_info(0)[0] / (1024**2)
    if free_vram_mb < limits.min_free_vram_mb:
        raise PreflightV2Error(f"Insufficient free VRAM: {free_vram_mb:.1f} MB < {limits.min_free_vram_mb:.1f} MB.")
    free_disk_gb = shutil.disk_usage(project_root).free / (1024**3)
    if free_disk_gb < limits.min_free_disk_gb:
        raise PreflightV2Error(f"Insufficient free disk: {free_disk_gb:.2f} GB < {limits.min_free_disk_gb:.2f} GB.")

    ta = torch.randn((512, 512), device="cuda:0")
    tb = torch.randn((512, 512), device="cuda:0")
    cuda_chk = float((ta @ tb).sum().item())
    del ta, tb
    torch.cuda.empty_cache()

    return {
        "python_version": sys.version.split()[0],
        "torch_version": torch.__version__,
        "avail_ram_gb": round(avail_ram_gb, 3),
        "total_ram_gb": round(total_ram_gb, 3),
        "gpu_name": gpu_name,
        "free_vram_mb": round(free_vram_mb, 1),
        "free_disk_gb": round(free_disk_gb, 2),
        "cuda_matmul_checksum": round(cuda_chk, 4),
    }


def build_test_evaluation_dry_run_v5(
    allowlist_key: str,
    *,
    project_root: Path = PROJECT_ROOT,
    gate_dir: Path = DEFAULT_SEALED_GATE_DIR,
) -> dict[str, Any]:
    """Read-only readiness validation for YOLO_PROTOCOL_B, PATCHCORE_A1, PATCHCORE_A2, or ALL.

    NEVER opens test gates or reads real test images, test labels, or pixel masks.
    """
    keys = ["YOLO_PROTOCOL_B", "PATCHCORE_A1", "PATCHCORE_A2"] if allowlist_key == "ALL" else [allowlist_key]
    for k in keys:
        if k not in APPROVED_MATERIALIZATION_SPECS:
            raise TestEvaluationRunnerV5Error(f"Unapproved experiment key: {k!r}")

    root = project_root.resolve()
    bundle = load_and_verify_freeze_manifests(project_root=root, verify_weights_on_disk=True)
    eval_cfg = build_evaluation_config_manifest(project_root=root)

    # Probe live hardware resources non-destructively (read-only)
    av_ram, tot_ram = get_system_ram_gb()
    free_vram = (torch.cuda.mem_get_info(0)[0] / (1024**2)) if torch.cuda.is_available() else 0.0
    free_disk = shutil.disk_usage(root).free / (1024**3)

    protocol_reports: dict[str, Any] = {}
    for k in keys:
        spec = APPROVED_MATERIALIZATION_SPECS[k]
        msum, _ = adapt_approved_manifest(k, project_root=root)
        if k == "YOLO_PROTOCOL_B":
            yf = bundle["yolo_freeze"]
            protocol_reports[k] = {
                "experiment_id": spec.experiment_id,
                "split_protocol": spec.protocol,
                "models_resolved": len(yf["frozen_models"]),
                "seeds": [int(m["seed"]) for m in yf["frozen_models"]],
                "frozen_best_pt_sha256_by_seed": {str(m["seed"]): m["best_checkpoint_sha256"] for m in yf["frozen_models"]},
                "selection_record_ids": [m["selection_record_id"] for m in yf["frozen_models"]],
                "test_images_expected": 484,
                "staging_requirements": {
                    "images_test": 484,
                    "anomalous_labels": 253,
                    "empty_background_labels": 231,
                    "data_yaml_nc": 73,
                },
                "locked_evaluation_settings": yf["locked_evaluation_settings"],
                "expected_metrics": eval_cfg["yolo_protocol_b"]["metrics_required"],
                "evaluator_implemented": True,
            }
        else:
            pblock = bundle["patchcore_freeze"]["protocol_a1" if k == "PATCHCORE_A1" else "protocol_a2"]
            protocol_reports[k] = {
                "experiment_id": spec.experiment_id,
                "split_protocol": spec.protocol,
                "models_resolved": int(pblock["models_count"]),
                "categories": [m["category"] for m in pblock["models"]],
                "valid_thresholds_resolved": len([m for m in pblock["models"] if m.get("threshold_artifact")]) if k == "PATCHCORE_A2" else 0,
                "toothbrush_policy": "NOT_CALIBRATABLE_AT_TARGET_ALPHA (operating-point blocked)" if k == "PATCHCORE_A2" else "THRESHOLD_FREE_ONLY",
                "test_images_expected": 1725,
                "staging_requirements": {
                    "test_images": 1725,
                    "normal_images": 467,
                    "anomalous_images_with_masks": 1258,
                    "categories": 15,
                },
                "preprocessing": eval_cfg["patchcore_a1" if k == "PATCHCORE_A1" else "patchcore_a2"]["preprocessing"]["config_id"],
                "expected_metrics": (
                    eval_cfg["patchcore_a1"]["metrics_required"]
                    if k == "PATCHCORE_A1"
                    else {
                        "threshold_free_15cats": eval_cfg["patchcore_a2"]["threshold_free_metrics"],
                        "threshold_dependent_14cats": eval_cfg["patchcore_a2"]["threshold_dependent_metrics_14_calibratable"],
                    }
                ),
                "evaluator_implemented": True,
            }

    return {
        "schema_version": "phase7_revision5.dry_run_report.v1",
        "runner": RUNNER_VERSION,
        "runner_sha256": sha256_file(Path(__file__).resolve()),
        "mode": "DRY_RUN_ONLY",
        "evaluated_at_utc": datetime.now(timezone.utc).replace(microsecond=0).isoformat(),
        "protected_hashes": bundle["protected"],
        "freeze_manifest_hashes": bundle["freeze_index"]["manifests"],
        "hardware_snapshot": {
            "python_version": sys.version.split()[0],
            "avail_ram_gb": round(av_ram, 3),
            "total_ram_gb": round(tot_ram, 3),
            "cuda_available": torch.cuda.is_available(),
            "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
            "free_vram_mb": round(free_vram, 1),
            "free_disk_gb": round(free_disk, 2),
        },
        "protocols": protocol_reports,
        "disclosures": RESEARCH_DISCLOSURES,
        "real_test_assets_accessed": False,
        "test_gate_dir_exists": gate_dir.exists(),
        "test_gate_opened": False,
        "test_evaluation_executed": False,
    }


def _export_patchcore_csvs(protocol_key: str, results_doc: dict[str, Any], out_dir: Path) -> None:
    pred_rows = []
    summary_rows = []
    for cat in sorted(results_doc["per_category_results"]):
        c = results_doc["per_category_results"][cat]
        pred_rows.extend(c["per_image_predictions"])
        tf = c["threshold_free_metrics"]
        td = c.get("threshold_dependent_metrics") or {}
        row = {
            "category": cat,
            "calibration_status": c["calibration_status"],
            "operating_point_eval_status": c["operating_point_eval_status"],
            "test_images": c["test_images_total"],
            "image_auroc": tf["image_auroc"],
            "image_auprc": tf["image_auprc"],
            "pixel_auroc": tf["pixel_auroc"],
            "pixel_aupro_fpr030": tf["pixel_aupro_fpr030"],
        }
        if protocol_key == "PATCHCORE_A2":
            row.update(
                {
                    "threshold_value": td.get("threshold_value", ""),
                    "normal_false_reject_rate": td.get("normal_false_reject_rate", ""),
                    "miss_rate_far": td.get("miss_rate_far", ""),
                    "precision": td.get("precision", ""),
                    "recall": td.get("recall", ""),
                    "f1": td.get("f1", ""),
                    "accuracy": td.get("accuracy", ""),
                }
            )
        summary_rows.append(row)

    pred_name = "raw_predictions_a1.csv" if protocol_key == "PATCHCORE_A1" else "raw_predictions_a2.csv"
    sum_name = "metrics_a1_threshold_free.csv" if protocol_key == "PATCHCORE_A1" else "metrics_a2_calibrated.csv"
    if pred_rows:
        with (out_dir / pred_name).open("w", encoding="utf-8", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(pred_rows[0].keys()))
            w.writeheader()
            w.writerows(pred_rows)
    if summary_rows:
        with (out_dir / sum_name).open("w", encoding="utf-8", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(summary_rows[0].keys()))
            w.writeheader()
            w.writerows(summary_rows)


def execute_sealed_test_evaluation_v5(
    *,
    allowlist_key: str,
    human_authorized_by: str,
    authorization_reason: str,
    recover_invocation_id: str | None = None,
    review_justification: str | None = None,
    project_root: Path = PROJECT_ROOT,
    gate_dir: Path = DEFAULT_SEALED_GATE_DIR,
    gpu_lock_path: Path = DEFAULT_GPU_LOCK_PATH,
) -> dict[str, Any]:
    """Authorized production entry point to open HardenedTestGate ONCE and evaluate a frozen protocol."""
    if allowlist_key not in APPROVED_MATERIALIZATION_SPECS:
        raise TestEvaluationRunnerV5Error(f"Unsupported allowlist_key for execution: {allowlist_key!r}")
    if not human_authorized_by.strip() or not authorization_reason.strip():
        raise TestEvaluationRunnerV5Error("human_authorized_by and authorization_reason are strictly required.")
    rec_inv = (recover_invocation_id or "").strip()
    rec_just = (review_justification or "").strip()
    if bool(rec_inv) != bool(rec_just):
        raise TestEvaluationRunnerV5Error(
            "Both recover_invocation_id and review_justification must be provided together."
        )

    root = project_root.resolve()
    bundle = load_and_verify_freeze_manifests(project_root=root, verify_weights_on_disk=True)
    spec = APPROVED_MATERIALIZATION_SPECS[allowlist_key]
    base_sha = bundle["protected"]["baseline_registry_sha256"]
    cfg_sha = sha256_file(root / spec.config_relpath)

    def _preflight() -> dict[str, Any]:
        return _check_hardware_preflight(project_root=root, gpu_lock_path=gpu_lock_path)

    def _run_work(preflight_info: dict[str, Any]) -> dict[str, Any]:
        ledger = _default_ledger(gate_dir)
        ledger.verify_integrity()

        if allowlist_key == "YOLO_PROTOCOL_B":
            yf = bundle["yolo_freeze"]
            sel_entries: list[tuple[Path, AppendOnlyRunRegistry]] = []
            for m in yf["frozen_models"]:
                reg = AppendOnlyRunRegistry(
                    registry_path=root / m["run_registry_path"],
                    experiment_id=spec.experiment_id,
                    split_protocol=spec.protocol,
                    parent_baseline_registry_hash=base_sha,
                    experiment_config_hash=cfg_sha,
                    project_root=root,
                )
                sel_entries.append((root / m["selection_record_path"], reg))
            primary_reg = sel_entries[0][1]
            results_path = root / "experiments/csdei_v1/phase6C_runs/yolo_protocol_b/eval_results_protocol_b.json"
            eval_out_dir = root / "experiments/csdei_v1/phase6C_runs/yolo_protocol_b/sealed_test_eval"
            exp_norm, exp_anom = 231, 253
        else:
            pblock = bundle["patchcore_freeze"]["protocol_a1" if allowlist_key == "PATCHCORE_A1" else "protocol_a2"]
            primary_reg = AppendOnlyRunRegistry(
                registry_path=root / pblock["run_registry_path"],
                experiment_id=spec.experiment_id,
                split_protocol=spec.protocol,
                parent_baseline_registry_hash=base_sha,
                experiment_config_hash=cfg_sha,
                project_root=root,
            )
            sel_entries = [(root / m["selection_record_path"], primary_reg) for m in pblock["models"]]
            out_sub = "patchcore_a1" if allowlist_key == "PATCHCORE_A1" else "patchcore_a2"
            eval_out_dir = root / "experiments/csdei_v1/phase6C_runs" / out_sub
            results_path = eval_out_dir / f"sealed_test_results_{out_sub}.json"
            exp_norm, exp_anom = 467, 1258

        if results_path.exists():
            raise FileExistsError(f"Refusing to overwrite existing test evaluation output: {results_path}")

        gate = Revision5HardenedTestGate(
            ledger=ledger,
            run_registry=primary_reg,
            allowlist_specs={allowlist_key: spec},
            project_root=root,
        )
        if rec_inv:
            cur_state = ledger.get_invocation_state(rec_inv)
            if cur_state != "FAILED_REQUIRES_REVIEW":
                raise TestEvaluationRunnerV5Error(
                    f"Cannot recover invocation {rec_inv!r} in state {cur_state!r}; expected 'FAILED_REQUIRES_REVIEW'."
                )
            hist = ledger.get_invocation_history(rec_inv)
            if hist[-1]["body"]["experiment_id"] != spec.experiment_id or hist[-1]["body"]["split_protocol"] != spec.protocol:
                raise TestEvaluationRunnerV5Error(
                    f"Invocation {rec_inv!r} belongs to another experiment/protocol."
                )
            m_path = root / spec.manifest_relpath
            if not m_path.is_file() or sha256_file(m_path) != spec.expected_manifest_sha256:
                raise TestEvaluationRunnerV5Error(f"Manifest integrity check failed for {m_path}")
            ledger.append_event(
                invocation_id=rec_inv,
                experiment_id=spec.experiment_id,
                split_protocol=spec.protocol,
                state="PENDING",
                payload={
                    "allowlist_key": allowlist_key,
                    "config_sha256": spec.expected_config_sha256,
                    "manifest_sha256": spec.expected_manifest_sha256,
                    "review_justification": rec_just,
                    "reviewed_by": human_authorized_by,
                },
            )
            ledger.append_event(
                invocation_id=rec_inv,
                experiment_id=spec.experiment_id,
                split_protocol=spec.protocol,
                state="AUTHORIZED",
                payload={
                    "human_authorized_by": human_authorized_by,
                    "authorization_reason": authorization_reason,
                    "recovered_from_failed_invocation": rec_inv,
                },
            )
            inv_id = rec_inv
        else:
            inv_id = gate.authorize_once(
                allowlist_key=allowlist_key,
                human_authorized_by=human_authorized_by,
                authorization_reason=authorization_reason,
            )
        stage_dir = gate_dir / f"staged_{allowlist_key.lower()}_{inv_id}"
        try:
            gate.verify_and_record_multi_selection(
                invocation_id=inv_id,
                allowlist_key=allowlist_key,
                selection_entries=sel_entries,
            )
            st_manifest = gate.stage_protocol_test(
                invocation_id=inv_id,
                allowlist_key=allowlist_key,
                selection_entries=sel_entries,
                staging_dir=stage_dir,
                expected_normal_test=exp_norm,
                expected_anomaly_test=exp_anom,
            )
            gate.start_multi_model_evaluation(
                invocation_id=inv_id,
                allowlist_key=allowlist_key,
                selection_entries=sel_entries,
                staging_dir=stage_dir,
            )
            if allowlist_key == "YOLO_PROTOCOL_B":
                eval_results = evaluate_yolo_multi_seed_v5(
                    frozen_models=bundle["yolo_freeze"]["frozen_models"],
                    staging_dir=stage_dir,
                    eval_output_dir=eval_out_dir,
                    eval_settings=bundle["yolo_freeze"]["locked_evaluation_settings"],
                    expected_num_classes=73,
                    device=0,
                    project_root=root,
                )
            else:
                batch_sz = 16 if allowlist_key == "PATCHCORE_A1" else 8
                pblock = bundle["patchcore_freeze"]["protocol_a1" if allowlist_key == "PATCHCORE_A1" else "protocol_a2"]
                eval_results = evaluate_patchcore_protocol_v5(
                    protocol_key=allowlist_key,
                    protocol_freeze_block=pblock,
                    staging_dir=stage_dir,
                    staging_manifest=st_manifest,
                    preprocessing_id=bundle["patchcore_freeze"]["canonical_preprocessing"]["config_id"],
                    eval_batch_size=batch_sz,
                    device="cuda",
                    project_root=root,
                )
                _export_patchcore_csvs(allowlist_key, eval_results, eval_out_dir)

            results_path.parent.mkdir(parents=True, exist_ok=True)
            out_doc = {
                "schema_version": "phase7_revision5.sealed_test_results.v1",
                "runner": RUNNER_VERSION,
                "invocation_id": inv_id,
                "allowlist_key": allowlist_key,
                "experiment_id": spec.experiment_id,
                "split_protocol": spec.protocol,
                "human_authorized_by": human_authorized_by,
                "authorization_reason": authorization_reason,
                "baseline_registry_sha256": base_sha,
                "preflight": preflight_info,
                "staged_count": st_manifest["staged_count"],
                "evaluation_results": eval_results,
                "disclosures": RESEARCH_DISCLOSURES,
                "completed_at_utc": datetime.now(timezone.utc).replace(microsecond=0).isoformat(),
            }
            results_path.write_text(json.dumps(out_doc, indent=2), encoding="utf-8")
            gate.complete_evaluation(
                invocation_id=inv_id,
                allowlist_key=allowlist_key,
                results_artifact_path=results_path,
            )
            return {
                "status": "COMPLETED",
                "invocation_id": inv_id,
                "results_artifact_path": results_path.relative_to(root).as_posix(),
                "results_artifact_sha256": sha256_file(results_path),
            }
        except Exception as exc:
            gate.fail_evaluation(
                invocation_id=inv_id,
                allowlist_key=allowlist_key,
                failure_reason=str(exc),
            )
            raise

    return _execute_with_safe_gpu_lock(
        preflight_fn=_preflight,
        gpu_lock_path=gpu_lock_path,
        holder_id=f"{RUNNER_VERSION}:{allowlist_key}:pid{os.getpid()}",
        work_fn=_run_work,
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="Phase 7 Revision 5 Sealed Test Evaluation Runner")
    parser.add_argument(
        "--experiment",
        choices=["YOLO_PROTOCOL_B", "PATCHCORE_A1", "PATCHCORE_A2", "ALL"],
        default="ALL",
    )
    parser.add_argument("--execute", action="store_true", help="Open sealed test gate and run authorized test evaluation.")
    parser.add_argument("--human-authorized-by", type=str, default="")
    parser.add_argument("--authorization-reason", type=str, default="")
    parser.add_argument(
        "--recover-invocation-id",
        type=str,
        default="",
        help="Optional FAILED_REQUIRES_REVIEW invocation_id to transition via FAILED_REQUIRES_REVIEW -> PENDING.",
    )
    parser.add_argument(
        "--review-justification",
        type=str,
        default="",
        help="Required audit justification when recovering a FAILED_REQUIRES_REVIEW invocation.",
    )
    parser.add_argument("--export-manifests", action="store_true", help="Write evaluation config & dry-run manifests.")
    args = parser.parse_args()

    if args.execute:
        if args.experiment == "ALL":
            raise TestEvaluationRunnerV5Error(
                "For safety and separate protocol isolation, `--execute` runs one protocol at a time "
                "(YOLO_PROTOCOL_B, PATCHCORE_A1, or PATCHCORE_A2)."
            )
        res = execute_sealed_test_evaluation_v5(
            allowlist_key=args.experiment,
            human_authorized_by=args.human_authorized_by,
            authorization_reason=args.authorization_reason,
            recover_invocation_id=args.recover_invocation_id or None,
            review_justification=args.review_justification or None,
        )
        print(json.dumps(res, indent=2))
        return 0

    dry = build_test_evaluation_dry_run_v5(args.experiment)
    if args.export_manifests:
        out_dir = PROJECT_ROOT / "experiments" / "csdei_v1" / "phase7_revision5"
        out_dir.mkdir(parents=True, exist_ok=True)
        cfg_manifest = build_evaluation_config_manifest()
        (out_dir / "evaluation_config_manifest.json").write_text(json.dumps(cfg_manifest, indent=2), encoding="utf-8")
        (out_dir / "dry_run_report_v5.json").write_text(json.dumps(dry, indent=2), encoding="utf-8")
    print(json.dumps(dry, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
