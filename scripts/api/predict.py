"""
Prediction API Wrapper
======================
Governance-enforced PatchCore CLI/API wrapper routed through CanonicalModelRegistry.
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path
from typing import Any, Dict

project_root = str(Path(__file__).resolve().parent.parent.parent)
if project_root not in sys.path:
    sys.path.append(project_root)

from scripts.api.category_router import route_inspection
from scripts.registry.calibration import RuntimeMode
from scripts.registry.canonical_registry import AppRuntimeConfig

logger = logging.getLogger(__name__)


def run_prediction(
    category: str,
    image_path: str,
    *,
    config: AppRuntimeConfig | None = None,
) -> Dict[str, Any]:
    cfg = config or AppRuntimeConfig.from_env(default_mode=RuntimeMode.CLEAN_RESEARCH)
    try:
        img_path_obj = Path(image_path)
        if not img_path_obj.exists():
            return {"status": "error", "message": f"Image file not found: {image_path}"}
        if not img_path_obj.is_file():
            return {"status": "error", "message": f"Path is not a file: {image_path}"}

        result = route_inspection(
            image_path=str(img_path_obj),
            category_key=category,
            config=cfg,
        )
        if result.get("status") != "success":
            return result

        return {
            "status": "success",
            "category": result.get("category"),
            "defect_type": result.get("defect_type"),
            "prediction": result.get("prediction"),
            "raw_score": round(float(result.get("raw_score", 0.0)), 4),
            "normalized_score": (
                round(float(result["normalized_score"]), 2)
                if result.get("normalized_score") is not None
                else None
            ),
            "heatmap_path": result.get("heatmap_path"),
            "runtime_mode": result.get("runtime_mode"),
            "model_id": result.get("model_id"),
            "model_family": result.get("model_family"),
            "checkpoint_sha256": result.get("checkpoint_sha256"),
            "protocol": result.get("protocol"),
            "preprocessing_configuration_id": result.get("preprocessing_configuration_id"),
            "calibration_artifact_id": result.get("calibration_artifact_id"),
            "device": result.get("device"),
        }
    except Exception as exc:
        logger.error("Error during prediction: %s", exc)
        return {"status": "error", "message": str(exc)}
