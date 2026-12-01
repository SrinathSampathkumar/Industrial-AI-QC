"""
YOLO Inspection API Router
==========================

Enforces CanonicalModelRegistry on /yolo/models and /yolo/inspect routes,
authoritative upload validation (signature, decodability, size limit),
path-sanitized errors, and SQLite application persistence.
"""

from __future__ import annotations

import os
import sys
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from fastapi import APIRouter, File, Query, UploadFile
from fastapi.responses import JSONResponse

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from backend.app_runtime import (  # noqa: E402
    APP_UPLOADS_DIR,
    AppDatabase,
    DEFAULT_DB_PATH,
    PROTOCOL_B,
    UploadValidationError,
    list_application_yolo_models,
    sanitize_error_message,
    validate_and_stage_upload,
)
from scripts.inference.yolo_detector import YOLODetector  # noqa: E402
from scripts.registry.calibration import RuntimeMode  # noqa: E402
from scripts.registry.canonical_registry import (  # noqa: E402
    APPLICATION_REGISTRY_PATH,
    AppRuntimeConfig,
    CanonicalModelRegistry,
    MVTEC_CATEGORIES,
    QuarantinedArtifactError,
    RegistryIntegrityError,
)

_LEGACY_SHORTCUT_TO_MODEL_ID = {
    "v2_baseline": "runs__detect__runs__mvtec__yolo11s_mvtec73_v2-6__weights__best.pt",
    "masks_v1": "models__checkpoints__best_masks_v1.pt",
    "finetuned": "runs__detect__runs__msme_defect_detection-3__weights__best.pt",
    "pretrained": "yolo11n.pt",
}

_UPLOAD_DIR = _PROJECT_ROOT / "backend" / "uploads"
_UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
router = APIRouter(prefix="/yolo", tags=["YOLO"])


def _get_registry(cfg: AppRuntimeConfig) -> CanonicalModelRegistry:
    reg_path_env = os.environ.get("INDUSTRIAL_QC_REGISTRY_PATH")
    if reg_path_env:
        reg_path = Path(reg_path_env)
    elif cfg.mode == RuntimeMode.APPLICATION_DEMO:
        reg_path = APPLICATION_REGISTRY_PATH
    else:
        reg_path = None
    return CanonicalModelRegistry(
        registry_path=reg_path,
        mode=cfg.mode,
        project_root=_PROJECT_ROOT,
        max_resident_models=1,
        device_policy=cfg.device_policy,
    )


def _get_db() -> AppDatabase:
    db_env = os.environ.get("INDUSTRIAL_QC_DB_PATH")
    return AppDatabase(Path(db_env) if db_env else DEFAULT_DB_PATH)


@router.get("/models")
def list_yolo_models():
    cfg = AppRuntimeConfig.from_env(default_mode=RuntimeMode.CLEAN_RESEARCH)
    creg = _get_registry(cfg)
    yolos = list_application_yolo_models(creg, mode=cfg.mode, protocol=cfg.protocol)
    return {
        "runtime_mode": cfg.mode.value,
        "protocol": PROTOCOL_B if cfg.mode == RuntimeMode.APPLICATION_DEMO else cfg.protocol,
        "benchmark_demo_mode": cfg.mode == RuntimeMode.APPLICATION_DEMO,
        "yolo_models": yolos,
    }


@router.post("/inspect")
async def yolo_inspect(
    category: str = Query(..., description="MVTec category (e.g. bottle, cable)"),
    model_id: Optional[str] = Query(
        None,
        description="Registered YOLO model_id (required in CLEAN_RESEARCH and APPLICATION_DEMO)",
    ),
    model: Optional[str] = Query(
        None,
        description="Deprecated legacy selector ('v2_baseline', 'masks_v1'); prohibited in CLEAN_RESEARCH and APPLICATION_DEMO",
    ),
    protocol: Optional[str] = Query(
        None,
        description="Explicit approved split protocol (mandatory in CLEAN_RESEARCH)",
    ),
    file: UploadFile = File(...),
):
    cfg = AppRuntimeConfig.from_env(default_mode=RuntimeMode.CLEAN_RESEARCH)
    creg = _get_registry(cfg)

    cat = category.lower().strip()
    if cat not in MVTEC_CATEGORIES:
        return JSONResponse(
            status_code=422,
            content={"status": "error", "message": f"Unknown category '{cat}'."},
        )

    staged_path: Path | None = None
    try:
        eff_protocol = protocol or (PROTOCOL_B if cfg.mode == RuntimeMode.APPLICATION_DEMO else cfg.protocol)
        if model is not None:
            if cfg.mode in {RuntimeMode.CLEAN_RESEARCH, RuntimeMode.APPLICATION_DEMO}:
                raise QuarantinedArtifactError(
                    f"Legacy YOLO selector model='{model}' is prohibited in {cfg.mode.value} mode; "
                    "specify verified clean model_id and approved protocol."
                )
            if model not in _LEGACY_SHORTCUT_TO_MODEL_ID:
                return JSONResponse(
                    status_code=400,
                    content={"status": "error", "message": f"Unknown legacy selector '{model}'."},
                )
            resolved_id = _LEGACY_SHORTCUT_TO_MODEL_ID[model]
        else:
            resolved_id = model_id or cfg.yolo_model_id

        if not resolved_id:
            return JSONResponse(
                status_code=403,
                content={
                    "status": "error",
                    "message": "No verified registered YOLO model_id provided or configured (fail closed).",
                },
            )

        # Reject invalid/unregistered model_ids BEFORE or alongside upload staging cleanly
        staged_path, safe_filename, _mime, _dims = await validate_and_stage_upload(
            file, stage_dir=_UPLOAD_DIR
        )

        detector = YOLODetector(
            mode=cfg.mode,
            protocol=eff_protocol,
            model_id=resolved_id,
            expected_category="mvtec_73",
            registry=creg,
            device_policy=cfg.device_policy,
        )
        result = detector.detect(image_path=str(staged_path), category=cat)
        detections = result.get("detections") or []
        top_det = max(detections, key=lambda d: float(d.get("confidence", 0.0))) if detections else None
        ins_id = f"yolo-{uuid.uuid4().hex[:12]}"
        status_label = "FAIL" if detections else "PASS"

        # Persist real YOLO inspection to SQLite in application mode
        if cfg.mode == RuntimeMode.APPLICATION_DEMO:
            _get_db().insert_inspection(
                {
                    "id": ins_id,
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                    "filename": safe_filename,
                    "category": cat,
                    "status": status_label,
                    "runtime_mode": result["runtime_mode"],
                    "protocol": result["protocol"],
                    "patchcore_protocol": None,
                    "patchcore_model_id": None,
                    "yolo_model_id": result["model_id"],
                    "yolo_seed": result.get("training_seed"),
                    "defect_type": (top_det.get("defect") or top_det.get("class")) if top_det else None,
                    "confidence": float(top_det["confidence"]) if top_det else None,
                    "raw_anomaly_score": None,
                    "threshold": None,
                    "calibration_status": "YOLO_OBJECT_DETECTION_ONLY",
                    "calibration_artifact_id": None,
                    "processing_time_s": float(result.get("processing_time") or 0.0),
                    "device": result.get("device"),
                    "benchmark_demo_mode": True,
                    "yolo_detections": detections,
                    "decision_note": "YOLO11s defect detection run independently via /yolo/inspect.",
                    "heatmap_relpath": None,
                }
            )

        return JSONResponse(
            content={
                "id": ins_id,
                "status": "success",
                "inspection_status": status_label,
                "benchmark_demo_mode": cfg.mode == RuntimeMode.APPLICATION_DEMO,
                "legacy_research_prohibited": cfg.mode == RuntimeMode.LEGACY_DEMO,
                **result,
            }
        )
    except UploadValidationError as exc:
        return JSONResponse(
            status_code=exc.status_code,
            content={"status": "error", "message": sanitize_error_message(exc.message)},
        )
    except (QuarantinedArtifactError, RegistryIntegrityError) as exc:
        return JSONResponse(
            status_code=403,
            content={"status": "error", "message": sanitize_error_message(exc)},
        )
    except KeyError as exc:
        return JSONResponse(
            status_code=404,
            content={"status": "error", "message": sanitize_error_message(exc)},
        )
    except FileNotFoundError as exc:
        return JSONResponse(
            status_code=404,
            content={"status": "error", "message": sanitize_error_message(exc)},
        )
    except Exception as exc:
        return JSONResponse(
            status_code=500,
            content={"status": "error", "message": sanitize_error_message(exc)},
        )
    finally:
        if staged_path is not None:
            staged_path.unlink(missing_ok=True)
