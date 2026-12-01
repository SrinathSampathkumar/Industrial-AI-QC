"""Phase 7 Revision 5 — Authorized PatchCore A1 Supplemental Pixel-AUROC Addendum Runner.

Read-only with respect to:
  - Completed A1 ledger invocation `inv_phase6c_patchcore_a1_mvtec_ref_v1_fb08becf37`
  - Original A1 outputs (`sealed_test_results_patchcore_a1.json`, `raw_predictions_a1.csv`,
    `metrics_a1_threshold_free.csv`)
  - Already-staged SHA-256-verified official MVTec A1 test directory
  - All frozen checkpoints, manifests, and Phase 6B canonical baseline registry.

Writes ONLY into a new, append-only supplemental directory:
  `experiments/csdei_v1/phase6C_runs/patchcore_a1/supplemental_pixel_auroc_addendum_v5/`
"""

from __future__ import annotations

import argparse
import collections
import csv
import importlib.metadata
import json
import os
import platform
import statistics
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image
from sklearn.metrics import average_precision_score, roc_auc_score

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from experiments.csdei_v1.phase6C_revision2.non_destructive_materializer_v2 import APPROVED_MATERIALIZATION_SPECS
from experiments.csdei_v1.phase6C_revision3.hardened_training_preflight import (
    DEFAULT_GPU_LOCK_PATH,
    get_system_ram_gb,
)
from experiments.csdei_v1.phase6C_revision5.yolo_protocol_b_runner_v5 import _execute_with_safe_gpu_lock
from experiments.csdei_v1.phase7_revision5.frozen_manifest_loader import (
    RESEARCH_DISCLOSURES,
    load_and_verify_freeze_manifests,
)
from experiments.csdei_v1.phase7_revision5.patchcore_test_evaluator_v5 import (
    _load_binary_mask,
    evaluate_patchcore_protocol_v5,
)
from experiments.csdei_v1.phase7_revision5.test_evaluation_runner_v5 import _check_hardware_preflight
from scripts.registry.canonical_registry import sha256_file
from scripts.registry.preprocessing import get_preprocessing_config

RUNNER_VERSION = "phase7_revision5.patchcore_a1_supplemental_addendum_v5"
ORIGINAL_A1_INVOCATION_ID = "inv_phase6c_patchcore_a1_mvtec_ref_v1_fb08becf37"
DEFAULT_A1_STAGED_DIR = (
    PROJECT_ROOT
    / "experiments"
    / "csdei_v1"
    / "phase6C_runs"
    / "sealed_test_gate"
    / f"staged_patchcore_a1_{ORIGINAL_A1_INVOCATION_ID}"
)
DEFAULT_ADDENDUM_OUT_DIR = (
    PROJECT_ROOT
    / "experiments"
    / "csdei_v1"
    / "phase6C_runs"
    / "patchcore_a1"
    / "supplemental_pixel_auroc_addendum_v5"
)


def _compute_preserved_raw_image_metrics(raw_csv_path: Path) -> dict[str, Any]:
    by_cat: dict[str, list[tuple[str, float, int]]] = collections.defaultdict(list)
    with raw_csv_path.open("r", encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            by_cat[row["category"]].append(
                (row["image_id"], float(row["raw_anomaly_score"]), 1 if row["is_anomaly"] == "True" else 0)
            )
    per_cat: dict[str, Any] = {}
    for cat in sorted(by_cat):
        scores = np.asarray([x[1] for x in by_cat[cat]], dtype=np.float64)
        targets = np.asarray([x[2] for x in by_cat[cat]], dtype=np.int64)
        per_cat[cat] = {
            "test_images": int(scores.size),
            "image_auroc": float(roc_auc_score(targets, scores)),
            "image_auprc": float(average_precision_score(targets, scores)),
            "scores_by_image_id": {x[0]: x[1] for x in by_cat[cat]},
        }
    return {
        "per_category": per_cat,
        "mean_image_auroc": statistics.mean(per_cat[c]["image_auroc"] for c in sorted(per_cat)),
        "mean_image_auprc": statistics.mean(per_cat[c]["image_auprc"] for c in sorted(per_cat)),
    }


def run_a1_supplemental_pixel_auroc(
    *,
    human_authorized_by: str,
    authorization_reason: str,
    project_root: Path = PROJECT_ROOT,
    staged_dir: Path = DEFAULT_A1_STAGED_DIR,
    addendum_out_dir: Path = DEFAULT_ADDENDUM_OUT_DIR,
    gpu_lock_path: Path = DEFAULT_GPU_LOCK_PATH,
) -> dict[str, Any]:
    if not human_authorized_by.strip() or not authorization_reason.strip():
        raise ValueError("human_authorized_by and authorization_reason are strictly required.")

    root = project_root.resolve()
    out_dir = addendum_out_dir.resolve()
    if out_dir.exists():
        raise FileExistsError(f"Refusing to overwrite existing A1 supplemental addendum directory: {out_dir}")

    a1_orig_json = root / "experiments/csdei_v1/phase6C_runs/patchcore_a1/sealed_test_results_patchcore_a1.json"
    a1_orig_raw = root / "experiments/csdei_v1/phase6C_runs/patchcore_a1/raw_predictions_a1.csv"
    a1_orig_csv = root / "experiments/csdei_v1/phase6C_runs/patchcore_a1/metrics_a1_threshold_free.csv"
    orig_hashes_before = {
        "sealed_test_results_patchcore_a1.json": sha256_file(a1_orig_json),
        "raw_predictions_a1.csv": sha256_file(a1_orig_raw),
        "metrics_a1_threshold_free.csv": sha256_file(a1_orig_csv),
    }

    bundle = load_and_verify_freeze_manifests(project_root=root, verify_weights_on_disk=True)
    spec_a1 = APPROVED_MATERIALIZATION_SPECS["PATCHCORE_A1"]
    manifest_csv_p = root / spec_a1.manifest_relpath
    if sha256_file(manifest_csv_p) != spec_a1.expected_manifest_sha256:
        raise RuntimeError("Protocol A1 manifest CSV hash mismatch.")

    sm_p = staged_dir / "STAGING_MANIFEST.json"
    if not sm_p.is_file():
        raise FileNotFoundError(f"A1 staging manifest missing: {sm_p}")
    sm_sha = sha256_file(sm_p)
    st_manifest = json.loads(sm_p.read_text(encoding="utf-8"))
    if st_manifest.get("invocation_id") != ORIGINAL_A1_INVOCATION_ID or len(st_manifest.get("staged_files", [])) != 1725:
        raise RuntimeError("A1 STAGING_MANIFEST invocation/count verification failed.")

    def _preflight() -> dict[str, Any]:
        return _check_hardware_preflight(project_root=root, gpu_lock_path=gpu_lock_path)

    def _run_work(preflight_info: dict[str, Any]) -> dict[str, Any]:
        started_utc = datetime.now(timezone.utc).replace(microsecond=0).isoformat()
        log_lines: list[str] = [
            f"[{started_utc}] START {RUNNER_VERSION}",
            f"Original A1 invocation: {ORIGINAL_A1_INVOCATION_ID}",
            f"Staged dir verified: {staged_dir} (STAGING_MANIFEST SHA-256={sm_sha})",
        ]

        # Re-verify staged test files + mask spatial/binary alignment statistics
        prep_cfg = get_preprocessing_config(bundle["patchcore_freeze"]["canonical_preprocessing"]["config_id"])
        target_hw = (prep_cfg.resize_height, prep_cfg.resize_width)
        mask_stats: dict[str, dict[str, int]] = collections.defaultdict(
            lambda: {
                "normal_images": 0,
                "anomalous_masks_validated": 0,
                "positive_gt_pixels": 0,
                "negative_gt_pixels": 0,
                "evaluated_pixels_total": 0,
                "spatial_aligned_count": 0,
            }
        )
        for it in st_manifest["staged_files"]:
            cat = str(it["category"])
            img_p = staged_dir / it["staged_relpath"]
            if not img_p.is_file() or sha256_file(img_p) != it["staged_sha256"]:
                raise RuntimeError(f"Staged A1 image integrity failed: {img_p}")
            if it["is_anomaly"]:
                mask_p = staged_dir / it["staged_mask_relpath"]
                if not mask_p.is_file() or sha256_file(mask_p) != it["staged_mask_sha256"]:
                    raise RuntimeError(f"Staged A1 mask integrity failed: {mask_p}")
                pm = _load_binary_mask(mask_p, target_size=target_hw)
                if tuple(pm.shape) != target_hw:
                    raise RuntimeError(f"Unexpected mask shape {tuple(pm.shape)} for {mask_p}")
                pos = int((pm == 1).sum().item())
                neg = int((pm == 0).sum().item())
                mask_stats[cat]["anomalous_masks_validated"] += 1
                mask_stats[cat]["positive_gt_pixels"] += pos
                mask_stats[cat]["negative_gt_pixels"] += neg
                mask_stats[cat]["evaluated_pixels_total"] += pos + neg
                mask_stats[cat]["spatial_aligned_count"] += 1
            else:
                pix = target_hw[0] * target_hw[1]
                mask_stats[cat]["normal_images"] += 1
                mask_stats[cat]["negative_gt_pixels"] += pix
                mask_stats[cat]["evaluated_pixels_total"] += pix
                mask_stats[cat]["spatial_aligned_count"] += 1

        log_lines.append("Verified all 1,725 staged A1 images and 1,258 binary ground-truth masks.")

        eval_results = evaluate_patchcore_protocol_v5(
            protocol_key="PATCHCORE_A1",
            protocol_freeze_block=bundle["patchcore_freeze"]["protocol_a1"],
            staging_dir=staged_dir,
            staging_manifest=st_manifest,
            preprocessing_id=prep_cfg.config_id,
            eval_batch_size=16,
            device="cuda",
            project_root=root,
        )

        # Cross-verify raw scores vs raw_predictions_a1.csv & AUPRO vs original sealed_test_results_patchcore_a1.json
        preserved_raw = _compute_preserved_raw_image_metrics(a1_orig_raw)
        orig_doc = json.loads(a1_orig_json.read_text(encoding="utf-8"))
        orig_cats = orig_doc["evaluation_results"]["per_category_results"]

        max_score_diff = 0.0
        max_aupro_diff = 0.0
        max_img_auroc_diff = 0.0
        max_img_auprc_diff = 0.0

        for cat in sorted(eval_results["per_category_results"]):
            c_res = eval_results["per_category_results"][cat]
            c_res["pixel_statistics"] = dict(mask_stats[cat])

            tf = c_res["threshold_free_metrics"]
            orig_aupro = float(orig_cats[cat]["threshold_free_metrics"]["pixel_aupro_fpr030"])
            max_aupro_diff = max(max_aupro_diff, abs(tf["pixel_aupro_fpr030"] - orig_aupro))

            ref_cat = preserved_raw["per_category"][cat]
            max_img_auroc_diff = max(max_img_auroc_diff, abs(tf["image_auroc"] - ref_cat["image_auroc"]))
            max_img_auprc_diff = max(max_img_auprc_diff, abs(tf["image_auprc"] - ref_cat["image_auprc"]))
            for pred in c_res["per_image_predictions"]:
                orig_sc = ref_cat["scores_by_image_id"][pred["image_id"]]
                max_score_diff = max(max_score_diff, abs(float(pred["raw_anomaly_score"]) - orig_sc))

            log_lines.append(
                f"  {cat:12s} | imgs={c_res['test_images_total']:3d} pix={mask_stats[cat]['evaluated_pixels_total']:8d} "
                f"| img_auroc={tf['image_auroc']:.6f} img_auprc={tf['image_auprc']:.6f} "
                f"| pix_auroc={tf['pixel_auroc']:.6f} pix_aupro={tf['pixel_aupro_fpr030']:.6f}"
            )

        ended_utc = datetime.now(timezone.utc).replace(microsecond=0).isoformat()
        sw_versions = {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "anomalib": importlib.metadata.version("anomalib"),
            "scikit_learn": importlib.metadata.version("scikit-learn"),
            "numpy": np.__version__,
        }

        out_dir.mkdir(parents=True, exist_ok=False)
        res_json_p = out_dir / "sealed_test_results_patchcore_a1_pixel_auroc_addendum.json"
        metrics_csv_p = out_dir / "metrics_a1_threshold_free_corrected_addendum.csv"
        raw_csv_p = out_dir / "raw_predictions_a1_addendum_verification.csv"
        prov_json_p = out_dir / "addendum_provenance_record.json"
        log_p = out_dir / "execution_console.log"
        sha_manifest_p = out_dir / "addendum_sha256_manifest.json"

        summary_rows = []
        pred_rows = []
        for cat in sorted(eval_results["per_category_results"]):
            c = eval_results["per_category_results"][cat]
            tf = c["threshold_free_metrics"]
            ps = c["pixel_statistics"]
            pred_rows.extend(c["per_image_predictions"])
            summary_rows.append(
                {
                    "category": cat,
                    "calibration_status": c["calibration_status"],
                    "operating_point_eval_status": c["operating_point_eval_status"],
                    "test_images": c["test_images_total"],
                    "normal_images": ps["normal_images"],
                    "anomalous_masks_validated": ps["anomalous_masks_validated"],
                    "evaluated_pixels_total": ps["evaluated_pixels_total"],
                    "positive_gt_pixels": ps["positive_gt_pixels"],
                    "image_auroc": tf["image_auroc"],
                    "image_auprc": tf["image_auprc"],
                    "pixel_auroc": tf["pixel_auroc"],
                    "pixel_aupro_fpr030": tf["pixel_aupro_fpr030"],
                }
            )

        with metrics_csv_p.open("w", encoding="utf-8", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(summary_rows[0].keys()))
            w.writeheader()
            w.writerows(summary_rows)

        with raw_csv_p.open("w", encoding="utf-8", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(pred_rows[0].keys()))
            w.writeheader()
            w.writerows(pred_rows)

        out_doc = {
            "schema_version": "phase7_revision5.patchcore_a1_supplemental_addendum.v1",
            "runner": RUNNER_VERSION,
            "addendum_role": "SUPPLEMENTAL_PIXEL_AUROC_AND_CORRECTED_RAW_IMAGE_METRIC_ADDENDUM",
            "original_invocation_id": ORIGINAL_A1_INVOCATION_ID,
            "original_results_preserved": True,
            "human_authorized_by": human_authorized_by,
            "authorization_reason": authorization_reason,
            "baseline_registry_sha256": bundle["protected"]["baseline_registry_sha256"],
            "patchcore_freeze_manifest_sha256": bundle["freeze_index"]["manifests"][
                "experiments/csdei_v1/phase7_pre_evaluation_freeze/patchcore_a1_a2_model_freeze_manifest.json"
            ],
            "staging_manifest_sha256": sm_sha,
            "preflight": preflight_info,
            "post_eval_avail_ram_gb": round(get_system_ram_gb()[0], 3),
            "software_versions": sw_versions,
            "started_at_utc": started_utc,
            "completed_at_utc": ended_utc,
            "cross_verification_against_original_a1": {
                "preserved_raw_csv_mean_image_auroc": preserved_raw["mean_image_auroc"],
                "preserved_raw_csv_mean_image_auprc": preserved_raw["mean_image_auprc"],
                "max_abs_raw_score_diff_vs_original_csv": max_score_diff,
                "max_abs_image_auroc_diff_vs_preserved_csv": max_img_auroc_diff,
                "max_abs_image_auprc_diff_vs_preserved_csv": max_img_auprc_diff,
                "max_abs_pixel_aupro_diff_vs_original_json": max_aupro_diff,
            },
            "evaluation_results": eval_results,
            "disclosures": RESEARCH_DISCLOSURES,
        }
        res_json_p.write_text(json.dumps(out_doc, indent=2), encoding="utf-8")

        orig_hashes_after = {
            "sealed_test_results_patchcore_a1.json": sha256_file(a1_orig_json),
            "raw_predictions_a1.csv": sha256_file(a1_orig_raw),
            "metrics_a1_threshold_free.csv": sha256_file(a1_orig_csv),
        }
        if orig_hashes_before != orig_hashes_after:
            raise RuntimeError("Original A1 outputs were unexpectedly modified!")

        prov_doc = {
            "schema_version": "phase7_revision5.addendum_provenance_record.v1",
            "original_a1_invocation_id": ORIGINAL_A1_INVOCATION_ID,
            "original_a1_artifacts_sha256_preserved": orig_hashes_after,
            "human_authorized_by": human_authorized_by,
            "authorization_reason": authorization_reason,
            "started_at_utc": started_utc,
            "completed_at_utc": ended_utc,
            "addendum_summary": eval_results["threshold_free_macro_mean"],
        }
        prov_json_p.write_text(json.dumps(prov_doc, indent=2), encoding="utf-8")

        log_lines.append(f"[{ended_utc}] COMPLETED {RUNNER_VERSION}")
        log_lines.append(
            f"Macro Mean: img_auroc={eval_results['threshold_free_macro_mean']['image_auroc']['mean']:.6f}, "
            f"img_auprc={eval_results['threshold_free_macro_mean']['image_auprc']['mean']:.6f}, "
            f"pix_auroc={eval_results['threshold_free_macro_mean']['pixel_auroc']['mean']:.6f}, "
            f"pix_aupro={eval_results['threshold_free_macro_mean']['pixel_aupro_fpr030']['mean']:.6f}"
        )
        log_p.write_text("\n".join(log_lines) + "\n", encoding="utf-8")

        sha_doc = {
            "generated_at_utc": ended_utc,
            "original_a1_preserved_sha256": orig_hashes_after,
            "addendum_outputs": {
                p.relative_to(root).as_posix(): {"sha256": sha256_file(p), "size_bytes": p.stat().st_size}
                for p in sorted([res_json_p, metrics_csv_p, raw_csv_p, prov_json_p, log_p])
            },
        }
        sha_manifest_p.write_text(json.dumps(sha_doc, indent=2), encoding="utf-8")

        return {
            "status": "COMPLETED",
            "addendum_dir": out_dir.relative_to(root).as_posix(),
            "macro_mean": eval_results["threshold_free_macro_mean"],
            "cross_verification": out_doc["cross_verification_against_original_a1"],
            "sha256_manifest_path": sha_manifest_p.relative_to(root).as_posix(),
            "sha256_manifest_sha256": sha256_file(sha_manifest_p),
        }

    return _execute_with_safe_gpu_lock(
        preflight_fn=_preflight,
        gpu_lock_path=gpu_lock_path,
        holder_id=f"{RUNNER_VERSION}:pid{os.getpid()}",
        work_fn=_run_work,
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="PatchCore A1 Supplemental Pixel-AUROC Addendum Runner")
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--human-authorized-by", type=str, default="")
    parser.add_argument("--authorization-reason", type=str, default="")
    args = parser.parse_args()
    if not args.execute:
        print(
            json.dumps(
                {
                    "mode": "DRY_RUN_CHECK",
                    "original_invocation_id": ORIGINAL_A1_INVOCATION_ID,
                    "staged_dir_exists": DEFAULT_A1_STAGED_DIR.is_dir(),
                    "addendum_out_exists": DEFAULT_ADDENDUM_OUT_DIR.exists(),
                },
                indent=2,
            )
        )
        return 0
    res = run_a1_supplemental_pixel_auroc(
        human_authorized_by=args.human_authorized_by,
        authorization_reason=args.authorization_reason,
    )
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
