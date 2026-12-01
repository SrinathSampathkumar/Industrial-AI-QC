"""
PatchCore Inference Script
==========================

Runs PatchCore anomaly inference exclusively via CanonicalModelRegistry
(or LEGACY_DEMO adapter when explicitly requested).
Enforces finite numeric checks, unified preprocessing, and full provenance.
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path
from typing import Any, Dict

import cv2
import numpy as np
import torch
from PIL import Image

project_root = str(Path(__file__).resolve().parent.parent.parent)
if project_root not in sys.path:
    sys.path.append(project_root)

from scripts.registry.calibration import (
    RuntimeMode,
    classify_anomaly_score,
    parse_runtime_mode,
    validate_finite_number,
)
from scripts.registry.canonical_registry import (
    APPROVED_PROTOCOLS,
    CanonicalModelRegistry,
    RegistryIntegrityError,
    resolve_runtime_device,
)
from scripts.registry.model_registry import ModelRegistry
from scripts.registry.preprocessing import build_patchcore_transform
from scripts.utils.scaler import ScoreScaler

logger = logging.getLogger(__name__)


def generate_heatmap(
    image_bgr: np.ndarray,
    anomaly_map_tensor: torch.Tensor,
    output_path: str,
) -> str:
    anomaly_map = anomaly_map_tensor.squeeze().cpu().numpy()
    minimum = anomaly_map.min()
    maximum = anomaly_map.max()
    if maximum > minimum:
        anomaly_map = (anomaly_map - minimum) / (maximum - minimum)

    heatmap = (anomaly_map * 255).astype(np.uint8)
    h, w = image_bgr.shape[:2]
    heatmap = cv2.resize(heatmap, (w, h), interpolation=cv2.INTER_LINEAR)
    heatmap = cv2.applyColorMap(heatmap, cv2.COLORMAP_JET)
    overlay = cv2.addWeighted(image_bgr, 0.6, heatmap, 0.4, 0)
    cv2.imwrite(output_path, overlay)
    return output_path


def predict_image(
    category: str,
    image_path: str,
    output_dir: str = "reports/heatmaps",
    mode: RuntimeMode | str | None = None,
    protocol: str | None = None,
    model_id: str | None = None,
    threshold_artifact_id: str | None = None,
    scaler_artifact_id: str | None = None,
    preprocessing_config_id: str = "patchcore_mvtec_256_rgb_v1",
    allow_threshold_free: bool = False,
    registry: CanonicalModelRegistry | None = None,
    device_policy: str = "auto",
    calibration_threshold: float | None = None,
    scaler: Any = None,
) -> Dict[str, Any]:
    effective_mode = parse_runtime_mode(mode)
    cat = category.lower().strip()
    img_path = Path(image_path)

    if not img_path.exists():
        raise FileNotFoundError(img_path)

    checkpoint_sha256: str | None = None
    resolved_model_id: str | None = model_id
    resolved_protocol: str | None = protocol
    calibration_artifact_id: str | None = None
    scaler_artifact_id_out: str | None = None
    threshold: float | None = None
    threshold_prov: dict[str, Any] = {}
    calibration_status_out: str | None = None

    if effective_mode in {RuntimeMode.CLEAN_RESEARCH, RuntimeMode.APPLICATION_DEMO}:
        if calibration_threshold is not None or scaler is not None:
            raise RegistryIntegrityError(
                "Arbitrary calibration_threshold or caller-supplied scaler injection is prohibited "
                f"in {effective_mode.value} mode; register clean threshold/scaler artifacts in CanonicalModelRegistry."
            )
        if protocol is None or not str(protocol).strip():
            raise RegistryIntegrityError(
                f"Explicit approved split protocol is mandatory for PatchCore inference in {effective_mode.value} mode."
            )
        if model_id is None or not str(model_id).strip():
            raise RegistryIntegrityError(
                f"Exact registered model_id is mandatory for PatchCore inference in {effective_mode.value} mode."
            )

        creg = registry or CanonicalModelRegistry(mode=effective_mode, device_policy=device_policy)
        reg_entry = creg.get_entry(model_id)
        entry_cal_status = str(reg_entry.get("calibration_status") or "")
        thresh_ref = reg_entry.get("threshold_reference") or {}
        if isinstance(thresh_ref, dict) and thresh_ref.get("eligibility"):
            calibration_status_out = str(thresh_ref.get("eligibility"))
        elif entry_cal_status:
            calibration_status_out = entry_cal_status
        else:
            calibration_status_out = (
                "THRESHOLD_FREE_ONLY"
                if APPROVED_PROTOCOLS.get(protocol, {}).get("threshold_free_only", False)
                else "CALIBRATED_NORMAL_ONLY"
            )

        is_proto_threshold_free = bool(APPROVED_PROTOCOLS.get(protocol, {}).get("threshold_free_only", False))
        is_entry_not_calibratable = calibration_status_out == "NOT_CALIBRATABLE_AT_TARGET_ALPHA"
        if allow_threshold_free and not (is_proto_threshold_free or is_entry_not_calibratable):
            raise RegistryIntegrityError(
                f"allow_threshold_free=True is only permitted on threshold-free protocols or NOT_CALIBRATABLE categories, not '{protocol}' ({cat})."
            )

        handle = creg.load_model_on_demand(
            model_id,
            split_protocol=protocol,
            expected_model_family="patchcore",
            expected_category=cat,
            expected_preprocessing_config_id=preprocessing_config_id,
            require_threshold_calibration=not allow_threshold_free,
            device_policy=device_policy,
        )
        model = handle.model
        checkpoint_sha256 = handle.checkpoint_sha256
        resolved_model_id = handle.model_id
        resolved_protocol = handle.split_protocol

        if not allow_threshold_free:
            if not threshold_artifact_id:
                raise RegistryIntegrityError(
                    "Registered threshold_artifact_id is mandatory for threshold-dependent inference."
                )
            threshold_prov = creg.resolve_threshold_artifact(
                threshold_artifact_id,
                expected_category=cat,
                expected_model_id=handle.model_id,
                expected_protocol=protocol,
                expected_model_sha256=handle.checkpoint_sha256,
                expected_preprocessing_config_id=preprocessing_config_id,
            )
            threshold = float(threshold_prov["threshold"])
            calibration_artifact_id = threshold_prov["artifact_id"]

        if scaler_artifact_id is not None:
            clean_scaler = ScoreScaler(mode=RuntimeMode.CLEAN_RESEARCH, registry=creg)
            scaler_obj = clean_scaler.load(
                cat,
                scaler_artifact_id=scaler_artifact_id,
                expected_model_id=handle.model_id,
                expected_protocol=protocol,
                expected_model_sha256=handle.checkpoint_sha256,
                expected_preprocessing_config_id=preprocessing_config_id,
            )
            scaler_prov = clean_scaler.provenance_cache[cat]
            scaler_artifact_id_out = scaler_prov["artifact_id"]
        else:
            scaler_obj = None
    else:
        # LEGACY_DEMO: explicitly opted in
        mr = ModelRegistry(mode=effective_mode, device_policy=device_policy)
        model = mr.load(cat)
        handle = mr.get_loaded_handle(cat)
        if handle is not None:
            checkpoint_sha256 = handle.checkpoint_sha256
            resolved_model_id = handle.model_id
            resolved_protocol = handle.split_protocol
        else:
            # Fast test-double contract path
            resolved_model_id = resolved_model_id or f"test_double::{cat}"
            checkpoint_sha256 = "test_double_unhashed"
            resolved_protocol = resolved_protocol or "LEGACY_DEMO"

        if calibration_threshold is not None:
            threshold = validate_finite_number(calibration_threshold, name="calibration_threshold")
            calibration_artifact_id = "explicit_legacy_demo_override"
        else:
            threshold, t_meta = mr.get_threshold_with_provenance(cat)
            calibration_artifact_id = t_meta.get("artifact_id")

        if scaler is not None:
            scaler_obj = scaler
            scaler_artifact_id_out = "legacy_test_double_scaler"
        else:
            legacy_scaler = ScoreScaler(mode=RuntimeMode.LEGACY_DEMO, registry=mr.canonical)
            legacy_scaler.load(cat)
            scaler_obj = legacy_scaler
            scaler_artifact_id_out = legacy_scaler.provenance_cache.get(cat, {}).get("artifact_id")

    # Enforce explicit device policy (reject CUDA if requested while unavailable)
    resolve_runtime_device(device_policy)
    device = next(model.parameters()).device

    image_bgr = cv2.imread(str(img_path))
    if image_bgr is None:
        raise ValueError(img_path)

    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    pil_image = Image.fromarray(image_rgb)
    transform = build_patchcore_transform(preprocessing_config_id)
    image_tensor = transform(pil_image).unsqueeze(0).to(device)

    original_pre_processor = getattr(model, "pre_processor", None)
    model.pre_processor = None
    try:
        with torch.no_grad():
            output = model(image_tensor)
    finally:
        model.pre_processor = original_pre_processor

    raw_score = 0.0
    if hasattr(output, "pred_score") and output.pred_score is not None:
        raw_score = float(output.pred_score.item())
    raw_score = validate_finite_number(raw_score, name="raw_score")

    if isinstance(scaler_obj, ScoreScaler):
        normalized_score: float | None = scaler_obj.normalize(raw_score, cat)
    elif scaler_obj is not None and hasattr(scaler_obj, "normalize"):
        normalized_score = validate_finite_number(scaler_obj.normalize(raw_score, cat), name="normalized_score")
    elif scaler_obj is not None and hasattr(scaler_obj, "transform"):
        val = float(scaler_obj.transform([[raw_score]])[0][0])
        normalized_score = float(max(0.0, min(100.0, validate_finite_number(val, name="normalized_score"))))
    else:
        normalized_score = None

    if allow_threshold_free:
        prediction = "UNTHRESHOLDED_SCORE_ONLY"
    else:
        assert threshold is not None
        if effective_mode in {RuntimeMode.CLEAN_RESEARCH, RuntimeMode.APPLICATION_DEMO}:
            prediction = classify_anomaly_score(raw_score, threshold)
        else:
            # Preserve strict finite check; classify strictly when clean, or standard legacy rule
            validate_finite_number(threshold, name="threshold")
            prediction = classify_anomaly_score(raw_score, threshold)

    if prediction == "Normal":
        defect_type = "good"
    elif prediction == "UNTHRESHOLDED_SCORE_ONLY":
        defect_type = "unthresholded"
    elif img_path.parent.name in {"uploads", "temp", "tmp"}:
        defect_type = "anomaly"
    else:
        defect_type = img_path.parent.name

    heatmap_path = None
    if hasattr(output, "anomaly_map") and output.anomaly_map is not None:
        save_dir = Path(output_dir) / cat
        save_dir.mkdir(parents=True, exist_ok=True)
        filename = f"{cat}_{defect_type}_{img_path.name}"
        heatmap_path = generate_heatmap(
            image_bgr=image_bgr,
            anomaly_map_tensor=output.anomaly_map,
            output_path=str(save_dir / filename),
        )

    return {
        "category": cat,
        "defect_type": defect_type,
        "prediction": prediction,
        "raw_score": raw_score,
        "normalized_score": normalized_score,
        "threshold": threshold,
        "heatmap_path": heatmap_path,
        "runtime_mode": effective_mode.value,
        "model_id": resolved_model_id,
        "model_family": "patchcore",
        "checkpoint_sha256": checkpoint_sha256,
        "protocol": resolved_protocol,
        "preprocessing_config_id": preprocessing_config_id,
        "preprocessing_configuration_id": preprocessing_config_id,
        "calibration_artifact_id": calibration_artifact_id,
        "calibration_status": calibration_status_out,
        "scaler_artifact_id": scaler_artifact_id_out,
        "device": str(device),
        "device_policy": device_policy,
    }
