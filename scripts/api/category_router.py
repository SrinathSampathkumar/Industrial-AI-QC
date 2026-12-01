"""
Category Router
===============

Routes an inspection request strictly through configured RuntimeMode and CanonicalModelRegistry.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict

from scripts.inference.inference_patchcore import predict_image
from scripts.registry.calibration import RuntimeMode
from scripts.registry.canonical_registry import (
    AppRuntimeConfig,
    CanonicalModelRegistry,
    RegistryIntegrityError,
)
from scripts.registry.model_registry import ModelRegistry


def route_inspection(
    image_path: str,
    category_key: str,
    *,
    config: AppRuntimeConfig | None = None,
) -> Dict[str, Any]:
    cfg = config or AppRuntimeConfig.from_env(default_mode=RuntimeMode.CLEAN_RESEARCH)
    cat = category_key.lower().strip()

    if cfg.mode == RuntimeMode.LEGACY_DEMO:
        reg = ModelRegistry(mode=RuntimeMode.LEGACY_DEMO, device_policy=cfg.device_policy)
        if not reg.is_trained(cat):
            return {
                "status": "model_not_ready",
                "category": cat,
                "message": f"No trained model available for '{cat}'.",
            }
        if not Path(image_path).exists():
            return {
                "status": "error",
                "message": f"Image not found: {image_path}",
            }
        result = predict_image(
            category=cat,
            image_path=image_path,
            mode=RuntimeMode.LEGACY_DEMO,
            device_policy=cfg.device_policy,
        )
        result["status"] = "success"
        return result

    # CLEAN_RESEARCH: fail closed unless exact protocol, clean model_id & threshold artifact are configured
    if not cfg.protocol:
        raise RegistryIntegrityError(
            "CLEAN_RESEARCH category routing requires explicit approved protocol (INDUSTRIAL_QC_PROTOCOL)."
        )
    model_id = cfg.patchcore_models.get(cat)
    if not model_id:
        raise RegistryIntegrityError(
            f"No clean canonical PatchCore model_id configured for category '{cat}' under '{cfg.protocol}'."
        )
    thresh_id = cfg.threshold_artifacts.get(cat)
    if not thresh_id and not cfg.allow_threshold_free:
        raise RegistryIntegrityError(
            f"No registered clean threshold_artifact_id configured for category '{cat}' under '{cfg.protocol}'."
        )
    if not Path(image_path).exists():
        return {"status": "error", "message": f"Image not found: {image_path}"}

    creg = CanonicalModelRegistry(mode=RuntimeMode.CLEAN_RESEARCH, device_policy=cfg.device_policy)
    result = predict_image(
        category=cat,
        image_path=image_path,
        mode=RuntimeMode.CLEAN_RESEARCH,
        protocol=cfg.protocol,
        model_id=model_id,
        threshold_artifact_id=thresh_id,
        scaler_artifact_id=cfg.scaler_artifacts.get(cat),
        allow_threshold_free=cfg.allow_threshold_free,
        registry=creg,
        device_policy=cfg.device_policy,
    )
    result["status"] = "success"
    return result
