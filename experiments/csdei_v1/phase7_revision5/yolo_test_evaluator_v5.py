"""Phase 7 Revision 5 — Frozen Multi-Seed YOLO11s Protocol B Test Evaluator.

Evaluates each frozen `best.pt` checkpoint (Seeds 42, 123, 456) independently — never as an
ensemble — against the staged Protocol B test dataset (`staging_dir/data.yaml`, `split="test"`)
using locked hyperparameters (`imgsz=640`, `conf=0.001`, `iou=0.6`, `rect=True`, `augment=False`).
"""

from __future__ import annotations

import gc
import os
import statistics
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

from scripts.registry.calibration import validate_finite_number
from scripts.registry.canonical_registry import RegistryIntegrityError, sha256_file


class YoloTestEvaluatorError(RegistryIntegrityError):
    """Raised when frozen YOLO checkpoint verification, configuration, or metric extraction fails."""


def _ensure_yolo_config_dir(yolo_config_dir: Path | None) -> None:
    cfg_dir = (
        yolo_config_dir
        or (PROJECT_ROOT / "experiments/csdei_v1/phase6C_runs/yolo_protocol_b/_ultralytics_cfg")
    ).resolve()
    cfg_dir.mkdir(parents=True, exist_ok=True)
    (cfg_dir / "Ultralytics").mkdir(parents=True, exist_ok=True)
    os.environ["YOLO_CONFIG_DIR"] = str(cfg_dir)


def _extract_confusion_counts(cm_matrix: Any, names: dict[int, str], nc: int) -> dict[str, Any]:
    """Extract per-class GT/pred/TP/FP/FN counts using Ultralytics ConfusionMatrix orientation.

    In Ultralytics `ConfusionMatrix.matrix` (shape `[nc+1, nc+1]`):
      - Rows index predicted class `dc` (row `nc` = missed detections / background FN).
      - Columns index ground-truth class `gc` (col `nc` = false positives on background).
    """
    import numpy as np

    mat = np.asarray(cm_matrix, dtype=np.int64)
    if mat.shape != (nc + 1, nc + 1):
        raise YoloTestEvaluatorError(f"Expected confusion matrix shape {(nc + 1, nc + 1)}, got {mat.shape}")

    per_class: list[dict[str, Any]] = []
    total_tp = 0
    total_fp = 0
    total_fn = 0
    total_gt = 0
    total_pred = 0

    for c in range(nc):
        tp = int(mat[c, c])
        col_sum = int(mat[:, c].sum())
        row_sum = int(mat[c, :].sum())
        fn = col_sum - tp
        fp = row_sum - tp
        total_tp += tp
        total_fp += fp
        total_fn += fn
        total_gt += col_sum
        total_pred += row_sum
        if col_sum > 0 or row_sum > 0:
            per_class.append(
                {
                    "class_id": c,
                    "class_name": str(names.get(c, f"class_{c}")),
                    "gt_instances": col_sum,
                    "pred_detections": row_sum,
                    "tp": tp,
                    "fp": fp,
                    "fn": fn,
                    "background_fp": int(mat[c, nc]),
                    "missed_to_background_fn": int(mat[nc, c]),
                }
            )

    return {
        "matrix_shape": list(mat.shape),
        "matrix": mat.tolist(),
        "fp_fn_summary": {
            "total_gt_instances": total_gt,
            "total_pred_detections": total_pred,
            "total_tp": total_tp,
            "total_fp": total_fp,
            "total_fn": total_fn,
            "confusion_matrix_conf_threshold_note": (
                "Ultralytics ConfusionMatrix applies discrete conf=0.25 (when val conf=0.001) at iou=0.6, "
                "whereas precision/recall/mAP integrate across the full PR curve."
            ),
        },
        "per_class_detection_counts": per_class,
    }


def evaluate_single_yolo_checkpoint_v5(
    *,
    seed: int,
    model_id: str,
    checkpoint_path: Path,
    expected_checkpoint_sha256: str,
    staging_dir: Path,
    eval_output_dir: Path,
    eval_settings: dict[str, Any],
    expected_num_classes: int = 73,
    device: Any = 0,
    yolo_config_dir: Path | None = None,
) -> dict[str, Any]:
    """Evaluate a single frozen YOLO best.pt checkpoint independently against staged test data."""
    if eval_settings.get("ensemble_authorized", False):
        raise YoloTestEvaluatorError("Cross-seed ensembling is prohibited; ensemble_authorized must be False.")
    if eval_settings.get("use_last_pt_prohibited", True) is not True:
        raise YoloTestEvaluatorError("use_last_pt_prohibited must remain True.")
    ckpt_p = checkpoint_path.resolve()
    if ckpt_p.name == "last.pt":
        raise YoloTestEvaluatorError(f"Evaluating last.pt is prohibited; frozen best.pt required: {ckpt_p}")
    if not ckpt_p.is_file():
        raise YoloTestEvaluatorError(f"Frozen YOLO checkpoint missing: {ckpt_p}")
    actual_sha = sha256_file(ckpt_p)
    if actual_sha != expected_checkpoint_sha256:
        raise YoloTestEvaluatorError(
            f"Frozen YOLO seed {seed} checkpoint SHA-256 mismatch: {actual_sha} != {expected_checkpoint_sha256}"
        )

    data_yaml = (staging_dir / "data.yaml").resolve()
    if not data_yaml.is_file():
        raise YoloTestEvaluatorError(f"Staged YOLO data.yaml missing: {data_yaml}")
    dy_doc = yaml.safe_load(data_yaml.read_text(encoding="utf-8"))
    if int(dy_doc.get("nc", -1)) != expected_num_classes or len(dy_doc.get("names", [])) != expected_num_classes:
        raise YoloTestEvaluatorError(
            f"Staged data.yaml class count mismatch: nc={dy_doc.get('nc')}, names={len(dy_doc.get('names', []))}"
        )

    _ensure_yolo_config_dir(yolo_config_dir)
    from ultralytics import YOLO

    t0 = time.perf_counter()
    prev_cuda_visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    model = YOLO(str(ckpt_p))
    try:
        head_nc = int(model.model.model[-1].nc)
        yaml_nc = int(model.model.yaml["nc"])
        names_len = len(model.names)
        if head_nc != expected_num_classes or yaml_nc != expected_num_classes or names_len != expected_num_classes:
            raise YoloTestEvaluatorError(
                f"Loaded YOLO seed {seed} checkpoint lost {expected_num_classes}-class invariant: "
                f"head_nc={head_nc}, yaml_nc={yaml_nc}, names={names_len}"
            )

        seed_out = (eval_output_dir / f"seed{seed}").resolve()
        seed_out.mkdir(parents=True, exist_ok=True)
        val_res = model.val(
            data=str(data_yaml),
            split="test",
            imgsz=int(eval_settings["eval_imgsz"]),
            conf=float(eval_settings["eval_conf"]),
            iou=float(eval_settings["eval_iou"]),
            rect=bool(eval_settings["eval_rect"]),
            augment=bool(eval_settings["eval_augment"]),
            device=device,
            project=str(seed_out),
            name="val",
            exist_ok=True,
            plots=True,
            verbose=False,
        )

        precision = validate_finite_number(float(val_res.box.mp), f"seed{seed}.precision")
        recall = validate_finite_number(float(val_res.box.mr), f"seed{seed}.recall")
        map50 = validate_finite_number(float(val_res.box.map50), f"seed{seed}.mAP50")
        map50_95 = validate_finite_number(float(val_res.box.map), f"seed{seed}.mAP50-95")

        ap_cls_idx = [int(i) for i in getattr(val_res.box, "ap_class_index", [])]
        per_class_ap: list[dict[str, Any]] = []
        for idx, cls_id in enumerate(ap_cls_idx):
            cls_p, cls_r, cls_ap50, cls_ap = val_res.box.class_result(idx)
            per_class_ap.append(
                {
                    "class_id": cls_id,
                    "class_name": str(model.names.get(cls_id, f"class_{cls_id}")),
                    "precision": validate_finite_number(float(cls_p), f"cls{cls_id}.p"),
                    "recall": validate_finite_number(float(cls_r), f"cls{cls_id}.r"),
                    "ap50": validate_finite_number(float(cls_ap50), f"cls{cls_id}.ap50"),
                    "ap50_95": validate_finite_number(float(cls_ap), f"cls{cls_id}.ap50_95"),
                }
            )

        cm_summary = _extract_confusion_counts(val_res.confusion_matrix.matrix, model.names, expected_num_classes)
        duration_s = round(time.perf_counter() - t0, 2)

        return {
            "seed": seed,
            "model_id": model_id,
            "checkpoint_path": ckpt_p.as_posix(),
            "checkpoint_sha256": actual_sha,
            "verified_num_classes": expected_num_classes,
            "evaluation_settings": {
                "imgsz": int(eval_settings["eval_imgsz"]),
                "conf": float(eval_settings["eval_conf"]),
                "iou": float(eval_settings["eval_iou"]),
                "rect": bool(eval_settings["eval_rect"]),
                "augment": bool(eval_settings["eval_augment"]),
                "device": device,
            },
            "metrics": {
                "precision": precision,
                "recall": recall,
                "mAP50": map50,
                "mAP50-95": map50_95,
            },
            "per_class_ap_count": len(per_class_ap),
            "per_class_ap": per_class_ap,
            "confusion_matrix": cm_summary["matrix"],
            "confusion_matrix_shape": cm_summary["matrix_shape"],
            "fp_fn_summary": cm_summary["fp_fn_summary"],
            "per_class_detection_counts": cm_summary["per_class_detection_counts"],
            "duration_seconds": duration_s,
            "evaluated_at_utc": datetime.now(timezone.utc).replace(microsecond=0).isoformat(),
        }
    finally:
        if prev_cuda_visible is None:
            os.environ.pop("CUDA_VISIBLE_DEVICES", None)
        else:
            os.environ["CUDA_VISIBLE_DEVICES"] = prev_cuda_visible
        del model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def evaluate_yolo_multi_seed_v5(
    *,
    frozen_models: list[dict[str, Any]],
    staging_dir: Path,
    eval_output_dir: Path,
    eval_settings: dict[str, Any],
    expected_num_classes: int = 73,
    device: Any = 0,
    project_root: Path = PROJECT_ROOT,
    yolo_config_dir: Path | None = None,
) -> dict[str, Any]:
    """Evaluate all frozen YOLO Protocol B checkpoints (Seeds 42, 123, 456) sequentially and independently."""
    if not frozen_models:
        raise YoloTestEvaluatorError("frozen_models cannot be empty.")
    if eval_settings.get("ensemble_authorized", False):
        raise YoloTestEvaluatorError("Cross-seed ensembling is prohibited; ensemble_authorized must be False.")
    if eval_settings.get("evaluate_each_seed_independently", True) is not True:
        raise YoloTestEvaluatorError("Independent per-seed evaluation is mandatory.")

    per_seed_results: dict[str, Any] = {}
    for entry in frozen_models:
        seed = int(entry["seed"])
        raw_ckpt = Path(entry["best_checkpoint_path"])
        ckpt_abs = raw_ckpt if raw_ckpt.is_absolute() else (project_root / raw_ckpt)
        res = evaluate_single_yolo_checkpoint_v5(
            seed=seed,
            model_id=str(entry["model_id"]),
            checkpoint_path=ckpt_abs,
            expected_checkpoint_sha256=str(entry["best_checkpoint_sha256"]),
            staging_dir=staging_dir,
            eval_output_dir=eval_output_dir,
            eval_settings=eval_settings,
            expected_num_classes=expected_num_classes,
            device=device,
            yolo_config_dir=yolo_config_dir,
        )
        res["best_epoch"] = int(entry["best_epoch"])
        res["reproducibility_note"] = entry.get("reproducibility_note", "")
        per_seed_results[str(seed)] = res

    aggregate: dict[str, Any] = {}
    for metric_name in ("precision", "recall", "mAP50", "mAP50-95"):
        vals = [per_seed_results[str(int(e["seed"]))]["metrics"][metric_name] for e in frozen_models]
        aggregate[metric_name] = {
            "values_by_seed": {str(int(e["seed"])): per_seed_results[str(int(e["seed"]))]["metrics"][metric_name] for e in frozen_models},
            "mean": statistics.mean(vals),
            "pop_std_ddof0": statistics.pstdev(vals) if len(vals) > 1 else 0.0,
            "sample_std_ddof1": statistics.stdev(vals) if len(vals) > 1 else 0.0,
        }

    return {
        "schema_version": "phase7_revision5.yolo_test_eval_results.v1",
        "protocol_type": "OBJECT_DETECTION_YOLO11S_PROTOCOL_B",
        "ensemble_used": False,
        "independent_per_seed_evaluation": True,
        "evaluated_seeds": [int(e["seed"]) for e in frozen_models],
        "per_seed_results": per_seed_results,
        "multi_seed_summary": aggregate,
    }
