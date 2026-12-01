"""
Industrial AI QC API (PatchCore Version)
========================================
FastAPI backend for multi-category PatchCore inspection enforced via
CanonicalModelRegistry (fail-closed CLEAN_RESEARCH default + explicit LEGACY_DEMO opt-in).
"""

from __future__ import annotations

import os
import uuid
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.responses import JSONResponse

from backend.yolo_api import router as yolo_router
from scripts.api.category_router import route_inspection
from scripts.registry.calibration import RuntimeMode
from scripts.registry.canonical_registry import (
    AppRuntimeConfig,
    CanonicalModelRegistry,
    MVTEC_CATEGORIES,
    QuarantinedArtifactError,
    RegistryIntegrityError,
)
from scripts.registry.model_registry import ModelRegistry

app = FastAPI(
    title="Industrial AI QC API",
    version="2.2.0",
    description="Multi-category Industrial Defect Detection governed by CanonicalModelRegistry",
)

app.include_router(yolo_router)

UPLOAD_DIR = Path("backend/uploads")
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".tif", ".webp"}


@app.get("/")
def home():
    cfg = AppRuntimeConfig.from_env(default_mode=RuntimeMode.CLEAN_RESEARCH)
    return {
        "message": "Industrial AI QC API",
        "version": "2.2.0",
        "status": "running",
        "runtime_mode": cfg.mode.value,
        "protocol": cfg.protocol,
    }


@app.get("/models/status")
def model_status():
    cfg = AppRuntimeConfig.from_env(default_mode=RuntimeMode.CLEAN_RESEARCH)
    reg_path_env = os.environ.get("INDUSTRIAL_QC_REGISTRY_PATH")
    reg_path = Path(reg_path_env) if reg_path_env else None
    if cfg.mode == RuntimeMode.CLEAN_RESEARCH:
        CanonicalModelRegistry(registry_path=reg_path, mode=RuntimeMode.CLEAN_RESEARCH)
        return JSONResponse(
            content={
                "runtime_mode": cfg.mode.value,
                "protocol": cfg.protocol,
                "categories": {
                    cat: bool(cfg.patchcore_models.get(cat) and (cfg.threshold_artifacts.get(cat) or cfg.allow_threshold_free))
                    for cat in sorted(MVTEC_CATEGORIES)
                },
            }
        )
    reg = ModelRegistry(mode=RuntimeMode.LEGACY_DEMO, registry_path=reg_path)
    return JSONResponse(
        content={
            "runtime_mode": cfg.mode.value,
            "categories": {cat: reg.is_trained(cat) for cat in reg.list_available()},
        }
    )


@app.post("/inspect")
async def inspect_image(
    category: str = Query(..., description="Product Category"),
    file: UploadFile = File(...),
):
    cfg = AppRuntimeConfig.from_env(default_mode=RuntimeMode.CLEAN_RESEARCH)
    ext = Path(file.filename or "upload").suffix.lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise HTTPException(status_code=415, detail=f"Unsupported file extension '{ext}'.")
    safe_name = f"{uuid.uuid4().hex}{ext}"
    image_path = UPLOAD_DIR / safe_name
    contents = await file.read()
    image_path.write_bytes(contents)

    try:
        result = route_inspection(
            image_path=str(image_path),
            category_key=category,
            config=cfg,
        )
        return JSONResponse(content=result)
    except (QuarantinedArtifactError, RegistryIntegrityError) as exc:
        raise HTTPException(status_code=403, detail=str(exc)) from exc
    except Exception as exc:
        return JSONResponse(status_code=500, content={"status": "error", "message": str(exc)})
    finally:
        image_path.unlink(missing_ok=True)
