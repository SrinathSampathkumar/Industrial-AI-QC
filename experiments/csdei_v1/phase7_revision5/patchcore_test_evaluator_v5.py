"""Phase 7 Revision 5 — Frozen Multi-Category PatchCore A1/A2 Test Evaluator.

Evaluates frozen per-category `model.pt` checkpoints sequentially (1 resident model at a time)
using canonical preprocessing `patchcore_mvtec_256_rgb_v1`:
  - Threshold-free (A1 all 15 categories, A2 all 15 categories):
      * `image_auroc`: `sklearn.metrics.roc_auc_score` on exact raw float64 image anomaly scores.
      * `image_auprc`: `sklearn.metrics.average_precision_score` on exact raw float64 image anomaly scores.
      * `pixel_auroc`: `sklearn.metrics.roc_auc_score` on exact flattened raw float64 category anomaly maps.
      * `pixel_aupro_fpr030`: `anomalib.metrics.aupro._AUPRO(fpr_limit=0.30)` using raw descending sort.
    NOTE: Anomalib `_AUROC` / `_AUPR` (`torchmetrics` BinaryROC / BinaryPrecisionRecallCurve) are intentionally
    NOT used because TorchMetrics automatically applies `torch.sigmoid()` to unbounded scores > 1.0, saturating
    PatchCore raw distance scores (>= 17.0 in float32) to 1.0 and distorting AUROC to 0.50.
  - Threshold-dependent (A2 14 calibrated categories ONLY; A1 & A2 toothbrush strictly blocked):
      `normal_false_reject_rate`, `miss_rate_far`, `f1`, `precision`, `recall`, `accuracy`
      using registered raw-score thresholds (`score > threshold`, NO test fitting/scaling).
"""

from __future__ import annotations

import gc
import statistics
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image
from sklearn.metrics import average_precision_score, roc_auc_score
from torchvision.transforms.v2 import InterpolationMode, Resize

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.registry.calibration import validate_finite_number
from scripts.registry.canonical_registry import RegistryIntegrityError, sha256_file
from scripts.registry.preprocessing import build_patchcore_transform, get_preprocessing_config


class PatchCoreTestEvaluatorError(RegistryIntegrityError):
    """Raised when PatchCore checkpoint, preprocessing, threshold rule, or metric check fails."""


def _load_frozen_patchcore_model(
    *,
    checkpoint_path: Path,
    expected_checkpoint_sha256: str,
    expected_category: str,
    expected_preprocessing_id: str,
    device: str,
) -> Any:
    if not checkpoint_path.is_file():
        raise PatchCoreTestEvaluatorError(f"Frozen PatchCore checkpoint missing: {checkpoint_path}")
    actual_sha = sha256_file(checkpoint_path)
    if actual_sha != expected_checkpoint_sha256:
        raise PatchCoreTestEvaluatorError(
            f"PatchCore {expected_category!r} checkpoint SHA mismatch: {actual_sha} != {expected_checkpoint_sha256}"
        )

    ckpt = torch.load(str(checkpoint_path), map_location="cpu", weights_only=False)
    if str(ckpt.get("category")) != expected_category:
        raise PatchCoreTestEvaluatorError(
            f"Checkpoint category mismatch: {ckpt.get('category')!r} != {expected_category!r}"
        )
    if str(ckpt.get("preprocessing_configuration")) != expected_preprocessing_id:
        raise PatchCoreTestEvaluatorError(
            f"Preprocessing mismatch in checkpoint: {ckpt.get('preprocessing_configuration')!r} != {expected_preprocessing_id!r}"
        )
    mb = ckpt.get("memory_bank")
    if not isinstance(mb, torch.Tensor) or mb.numel() == 0:
        raise PatchCoreTestEvaluatorError(f"Empty/invalid memory_bank in {checkpoint_path}")

    from anomalib.models import Patchcore

    # Construct architecture offline (pre_trained=False) and restore exact frozen weights & memory bank
    model = Patchcore(
        backbone=str(ckpt["backbone"]),
        layers=list(ckpt["layers"]),
        pre_trained=False,
        coreset_sampling_ratio=float(ckpt["coreset_sampling_ratio"]),
        num_neighbors=int(ckpt["num_neighbors"]),
        pre_processor=False,
        post_processor=False,
        evaluator=False,
        visualizer=False,
    )
    sd = {k: v for k, v in dict(ckpt["model_state_dict"]).items() if k != "memory_bank"}
    incompat = model.model.load_state_dict(sd, strict=False)
    unexpected = [k for k in incompat.unexpected_keys if k != "memory_bank"]
    missing = [k for k in incompat.missing_keys if k != "memory_bank"]
    if unexpected or missing:
        raise PatchCoreTestEvaluatorError(
            f"Frozen PatchCore state_dict mismatch for {expected_category!r}: missing={missing}, unexpected={unexpected}"
        )
    model.model.memory_bank = mb.clone()
    model.model.to(device).eval()
    return model


def _load_binary_mask(
    mask_path: Path | None,
    *,
    target_size: tuple[int, int],
) -> torch.Tensor:
    if mask_path is None:
        return torch.zeros(target_size, dtype=torch.long)
    from torchvision.transforms.v2.functional import to_image

    pil_mask = Image.open(mask_path).convert("L")
    t_mask = to_image(pil_mask)
    resized = Resize(target_size, interpolation=InterpolationMode.NEAREST, antialias=False)(t_mask)
    return (resized.squeeze(0) > 0).to(torch.long)


def _compute_raw_auroc(scores: np.ndarray, targets: np.ndarray, label: str) -> float:
    """Compute exact rank/trapezoidal AUROC on unbounded raw float64 anomaly scores without sigmoid."""
    s64 = np.asarray(scores, dtype=np.float64).reshape(-1)
    y = np.asarray(targets, dtype=np.int64).reshape(-1)
    if s64.size == 0 or s64.size != y.size:
        raise PatchCoreTestEvaluatorError(f"{label}: invalid empty/mismatched score array ({s64.size} vs {y.size}).")
    if not np.all(np.isfinite(s64)):
        raise PatchCoreTestEvaluatorError(f"{label}: non-finite raw anomaly scores detected.")
    uniq = np.unique(y)
    if set(uniq.tolist()) != {0, 1}:
        raise PatchCoreTestEvaluatorError(f"{label}: AUROC requires both normal (0) and anomaly (1) classes, got {uniq.tolist()}.")
    return validate_finite_number(float(roc_auc_score(y, s64)), label)


def _compute_raw_auprc(scores: np.ndarray, targets: np.ndarray, label: str) -> float:
    """Compute exact average-precision AUPRC on unbounded raw float64 anomaly scores without sigmoid."""
    s64 = np.asarray(scores, dtype=np.float64).reshape(-1)
    y = np.asarray(targets, dtype=np.int64).reshape(-1)
    if s64.size == 0 or s64.size != y.size:
        raise PatchCoreTestEvaluatorError(f"{label}: invalid empty/mismatched score array ({s64.size} vs {y.size}).")
    if not np.all(np.isfinite(s64)):
        raise PatchCoreTestEvaluatorError(f"{label}: non-finite raw anomaly scores detected.")
    uniq = np.unique(y)
    if set(uniq.tolist()) != {0, 1}:
        raise PatchCoreTestEvaluatorError(f"{label}: AUPRC requires both normal (0) and anomaly (1) classes, got {uniq.tolist()}.")
    return validate_finite_number(float(average_precision_score(y, s64)), label)


def _compute_operating_point_metrics(
    *,
    scores: list[float],
    targets: list[int],
    threshold_value: float,
) -> dict[str, Any]:
    tp = sum(1 for s, y in zip(scores, targets) if y == 1 and s > threshold_value)
    fn = sum(1 for s, y in zip(scores, targets) if y == 1 and not (s > threshold_value))
    fp = sum(1 for s, y in zip(scores, targets) if y == 0 and s > threshold_value)
    tn = sum(1 for s, y in zip(scores, targets) if y == 0 and not (s > threshold_value))

    total_norm = tn + fp
    total_anom = tp + fn
    total = total_norm + total_anom
    if total_norm == 0 or total_anom == 0:
        raise PatchCoreTestEvaluatorError(
            f"Operating-point evaluation requires both normal and anomalous samples (norm={total_norm}, anom={total_anom})."
        )

    nfrr = fp / float(total_norm)
    far = fn / float(total_anom)
    precision = tp / float(tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / float(total_anom)
    f1 = (2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    acc = (tp + tn) / float(total)
    return {
        "decision_rule": "score > threshold",
        "threshold_value": float(threshold_value),
        "counts": {"tp": tp, "tn": tn, "fp": fp, "fn": fn, "total": total},
        "normal_false_reject_rate": validate_finite_number(nfrr, "normal_false_reject_rate"),
        "miss_rate_far": validate_finite_number(far, "miss_rate_far"),
        "precision": validate_finite_number(precision, "precision"),
        "recall": validate_finite_number(recall, "recall"),
        "f1": validate_finite_number(f1, "f1"),
        "accuracy": validate_finite_number(acc, "accuracy"),
    }


def evaluate_patchcore_category_v5(
    *,
    protocol_key: str,
    model_entry: dict[str, Any],
    category_items: list[dict[str, Any]],
    staging_dir: Path,
    preprocessing_id: str = "patchcore_mvtec_256_rgb_v1",
    eval_batch_size: int = 8,
    device: str = "cuda",
    project_root: Path = PROJECT_ROOT,
) -> dict[str, Any]:
    """Evaluate a single frozen PatchCore category checkpoint on staged official MVTec test items."""
    if protocol_key not in {"PATCHCORE_A1", "PATCHCORE_A2"}:
        raise PatchCoreTestEvaluatorError(f"Unsupported PatchCore protocol_key: {protocol_key!r}")
    if not category_items:
        raise PatchCoreTestEvaluatorError(f"Empty test items for category {model_entry['category']!r}")

    cat = str(model_entry["category"])
    thresh_art = model_entry.get("threshold_artifact")
    if protocol_key == "PATCHCORE_A1" and thresh_art is not None:
        raise PatchCoreTestEvaluatorError(f"PatchCore A1 forbids thresholds (got threshold_artifact for {cat!r}).")
    if protocol_key == "PATCHCORE_A2" and cat == "toothbrush" and thresh_art is not None:
        raise PatchCoreTestEvaluatorError("Toothbrush threshold_artifact must be None (NOT_CALIBRATABLE_AT_TARGET_ALPHA).")

    prep_cfg = get_preprocessing_config(preprocessing_id)
    transform = build_patchcore_transform(prep_cfg.config_id)
    target_hw = (prep_cfg.resize_height, prep_cfg.resize_width)

    raw_ckpt = Path(model_entry["checkpoint_path"])
    ckpt_abs = raw_ckpt if raw_ckpt.is_absolute() else (project_root / raw_ckpt)

    t0 = time.perf_counter()
    model = _load_frozen_patchcore_model(
        checkpoint_path=ckpt_abs,
        expected_checkpoint_sha256=str(model_entry["checkpoint_sha256"]),
        expected_category=cat,
        expected_preprocessing_id=prep_cfg.config_id,
        device=device,
    )

    try:
        from anomalib.metrics.aupro import _AUPRO

        raw_scores: list[float] = []
        img_targets: list[int] = []
        anomaly_maps: list[torch.Tensor] = []
        pixel_masks: list[torch.Tensor] = []
        per_image_predictions: list[dict[str, Any]] = []

        sorted_items = sorted(category_items, key=lambda x: str(x["staged_relpath"]))
        with torch.no_grad():
            for start in range(0, len(sorted_items), max(1, int(eval_batch_size))):
                batch_items = sorted_items[start : start + max(1, int(eval_batch_size))]
                tensors = []
                for it in batch_items:
                    img_p = (staging_dir / it["staged_relpath"]).resolve()
                    pil_img = Image.open(img_p).convert("RGB")
                    tensors.append(transform(pil_img))
                batch_t = torch.stack(tensors, dim=0).to(device)
                out = model.model(batch_t)
                b_scores = out.pred_score.detach().cpu().reshape(-1).tolist()
                b_maps = out.anomaly_map.detach().cpu()
                if b_maps.ndim == 4 and b_maps.shape[1] == 1:
                    b_maps = b_maps.squeeze(1)

                for idx, it in enumerate(batch_items):
                    sc = validate_finite_number(float(b_scores[idx]), f"{cat}.{it['image_id']}")
                    y_img = 1 if bool(it["is_anomaly"]) else 0
                    m_rel = it.get("staged_mask_relpath")
                    mask_abs = (staging_dir / m_rel).resolve() if m_rel else None
                    if y_img == 1 and mask_abs is None:
                        raise PatchCoreTestEvaluatorError(
                            f"Anomalous MVTec test image missing staged mask: {it['image_id']!r}"
                        )
                    pm = _load_binary_mask(mask_abs, target_size=target_hw)
                    raw_scores.append(sc)
                    img_targets.append(y_img)
                    anomaly_maps.append(b_maps[idx].to(torch.float32))
                    pixel_masks.append(pm)
                    per_image_predictions.append(
                        {
                            "category": cat,
                            "image_id": it["image_id"],
                            "defect_label": it["defect_label"],
                            "is_anomaly": bool(y_img),
                            "raw_anomaly_score": sc,
                        }
                    )

        img_score_np = np.asarray(raw_scores, dtype=np.float64)
        img_target_np = np.asarray(img_targets, dtype=np.int64)
        pix_map_t = torch.stack(anomaly_maps, dim=0)
        pix_mask_t = torch.stack(pixel_masks, dim=0)

        image_auroc = _compute_raw_auroc(img_score_np, img_target_np, f"{cat}.image_auroc")
        image_auprc = _compute_raw_auprc(img_score_np, img_target_np, f"{cat}.image_auprc")
        pixel_auroc = _compute_raw_auroc(
            pix_map_t.reshape(-1).numpy().astype(np.float64),
            pix_mask_t.reshape(-1).numpy().astype(np.int64),
            f"{cat}.pixel_auroc",
        )

        # `_AUPRO` uses exact global descending `torch.argsort` over raw scores without sigmoid.
        aupro_pix = _AUPRO(fpr_limit=0.30)
        aupro_pix.update(pix_map_t, pix_mask_t)
        pixel_aupro_fpr030 = validate_finite_number(float(aupro_pix.compute()), f"{cat}.pixel_aupro_fpr030")

        threshold_free = {
            "image_auroc": image_auroc,
            "image_auprc": image_auprc,
            "pixel_auroc": pixel_auroc,
            "pixel_aupro_fpr030": pixel_aupro_fpr030,
        }
        metric_impl = {
            "image_auroc": "sklearn.metrics.roc_auc_score(raw_float64)",
            "image_auprc": "sklearn.metrics.average_precision_score(raw_float64)",
            "pixel_auroc": "sklearn.metrics.roc_auc_score(raw_float64_full_category)",
            "pixel_aupro_fpr030": "anomalib.metrics.aupro._AUPRO(fpr_limit=0.30)",
        }

        if protocol_key == "PATCHCORE_A1":
            cal_status = "THRESHOLD_FREE_ONLY"
            op_eval_status = "PROHIBITED_BY_PROTOCOL_A1"
            op_metrics = None
        else:
            cal_status = str(model_entry["calibration_status"])
            if cat == "toothbrush" or cal_status != "CALIBRATED_NORMAL_ONLY" or thresh_art is None:
                op_eval_status = "BLOCKED_NOT_CALIBRATABLE_AT_TARGET_ALPHA"
                op_metrics = None
            else:
                t_path = Path(thresh_art["artifact_path"])
                t_abs = t_path if t_path.is_absolute() else (project_root / t_path)
                if not t_abs.is_file() or sha256_file(t_abs) != thresh_art["artifact_sha256"]:
                    raise PatchCoreTestEvaluatorError(f"Threshold artifact SHA mismatch for {cat!r}: {t_abs}")
                op_eval_status = "EVALUATED_REGISTERED_CONFORMAL_THRESHOLD"
                op_metrics = _compute_operating_point_metrics(
                    scores=raw_scores,
                    targets=img_targets,
                    threshold_value=float(thresh_art["threshold_value"]),
                )
                for p in per_image_predictions:
                    p["predicted_anomaly"] = p["raw_anomaly_score"] > float(thresh_art["threshold_value"])

        return {
            "category": cat,
            "model_id": model_entry["model_id"],
            "checkpoint_sha256": model_entry["checkpoint_sha256"],
            "test_images_total": len(sorted_items),
            "test_normal_count": sum(1 for y in img_targets if y == 0),
            "test_anomaly_count": sum(1 for y in img_targets if y == 1),
            "preprocessing_configuration": prep_cfg.config_id,
            "calibration_status": cal_status,
            "operating_point_eval_status": op_eval_status,
            "threshold_free_metrics": threshold_free,
            "metric_implementation": metric_impl,
            "threshold_dependent_metrics": op_metrics,
            "per_image_predictions": per_image_predictions,
            "duration_seconds": round(time.perf_counter() - t0, 2),
            "evaluated_at_utc": datetime.now(timezone.utc).replace(microsecond=0).isoformat(),
        }
    finally:
        del model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def evaluate_patchcore_protocol_v5(
    *,
    protocol_key: str,
    protocol_freeze_block: dict[str, Any],
    staging_dir: Path,
    staging_manifest: dict[str, Any],
    preprocessing_id: str = "patchcore_mvtec_256_rgb_v1",
    eval_batch_size: int = 8,
    device: str = "cuda",
    project_root: Path = PROJECT_ROOT,
) -> dict[str, Any]:
    """Evaluate all 15 frozen PatchCore category models sequentially with strict protocol isolation."""
    items_by_cat: dict[str, list[dict[str, Any]]] = {}
    for it in staging_manifest.get("staged_files", []):
        items_by_cat.setdefault(str(it["category"]), []).append(it)

    per_category: dict[str, Any] = {}
    for m_entry in sorted(protocol_freeze_block["models"], key=lambda x: str(x["category"])):
        cat = str(m_entry["category"])
        res = evaluate_patchcore_category_v5(
            protocol_key=protocol_key,
            model_entry=m_entry,
            category_items=items_by_cat.get(cat, []),
            staging_dir=staging_dir,
            preprocessing_id=preprocessing_id,
            eval_batch_size=eval_batch_size,
            device=device,
            project_root=project_root,
        )
        per_category[cat] = res

    tf_summary = {}
    for m_name in ("image_auroc", "image_auprc", "pixel_auroc", "pixel_aupro_fpr030"):
        vals = [per_category[c]["threshold_free_metrics"][m_name] for c in sorted(per_category)]
        tf_summary[m_name] = {
            "mean": statistics.mean(vals),
            "categories_count": len(vals),
        }

    td_summary = None
    if protocol_key == "PATCHCORE_A2":
        cal_cats = [
            c
            for c in sorted(per_category)
            if per_category[c]["threshold_dependent_metrics"] is not None
        ]
        td_summary = {
            "calibrated_categories_count": len(cal_cats),
            "blocked_categories": [
                c
                for c in sorted(per_category)
                if per_category[c]["threshold_dependent_metrics"] is None
            ],
        }
        for m_name in ("normal_false_reject_rate", "miss_rate_far", "precision", "recall", "f1", "accuracy"):
            vals = [per_category[c]["threshold_dependent_metrics"][m_name] for c in cal_cats]
            td_summary[f"{m_name}_mean_14cats"] = statistics.mean(vals) if vals else None

    return {
        "schema_version": "phase7_revision5.patchcore_test_eval_results.v1",
        "protocol_key": protocol_key,
        "experiment_id": protocol_freeze_block["experiment_id"],
        "split_protocol": protocol_freeze_block["split_protocol"],
        "preprocessing_configuration": preprocessing_id,
        "categories_evaluated": len(per_category),
        "threshold_free_macro_mean": tf_summary,
        "threshold_dependent_macro_mean": td_summary,
        "per_category_results": per_category,
    }
