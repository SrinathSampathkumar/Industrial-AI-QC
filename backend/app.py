"""
Industrial AI QC — Hybrid Inspection API
=========================================
FastAPI backend that enforces CanonicalModelRegistry across startup,
/health, /categories, /models, /inspect, /yolo/*, /history, /reports,
and /analytics routes.

Default startup remains fail-closed CLEAN_RESEARCH unless explicitly opted into
APPLICATION_DEMO (using configs/application_model_registry.json) or LEGACY_DEMO.
"""

from __future__ import annotations

import base64
import json
import logging
import os
import sys
import uuid
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, HTTPException, Query, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, PlainTextResponse

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from backend.app_runtime import (  # noqa: E402
    APP_HEATMAPS_DIR,
    APP_UPLOADS_DIR,
    AppDatabase,
    DEFAULT_DB_PATH,
    PROTOCOL_A1,
    PROTOCOL_A2,
    PROTOCOL_B,
    UploadValidationError,
    check_gpu_operational,
    get_max_upload_bytes,
    list_application_categories,
    list_application_yolo_models,
    run_application_demo_inspection,
    sanitize_error_message,
    validate_and_stage_upload,
)
from backend.yolo_api import router as yolo_router  # noqa: E402
from scripts.inference.report_generator import ReportGenerator  # noqa: E402
from scripts.inference.yolo_patchcore_pipeline import HybridInspectionPipeline  # noqa: E402
from scripts.registry.calibration import RuntimeMode  # noqa: E402
from scripts.registry.canonical_registry import (  # noqa: E402
    APPLICATION_REGISTRY_PATH,
    AppRuntimeConfig,
    CanonicalModelRegistry,
    MVTEC_CATEGORIES,
    QuarantinedArtifactError,
    RegistryIntegrityError,
)
from scripts.registry.model_registry import ModelRegistry  # noqa: E402

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
)
log = logging.getLogger("api")

BACKEND_DIR = BASE_DIR / "backend"
UPLOADS_DIR = BACKEND_DIR / "uploads"
RESULTS_DIR = BACKEND_DIR / "results"
UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
(RESULTS_DIR / "heatmaps").mkdir(parents=True, exist_ok=True)
APP_HEATMAPS_DIR.mkdir(parents=True, exist_ok=True)
APP_UPLOADS_DIR.mkdir(parents=True, exist_ok=True)

_services: dict = {}


def _get_allowed_origins() -> list[str]:
    raw = os.environ.get("INDUSTRIAL_QC_ALLOWED_ORIGINS", "").strip()
    if raw:
        origins = [o.strip() for o in raw.split(",") if o.strip() and o.strip() != "*"]
        if origins:
            return origins
    return ["http://127.0.0.1:5173", "http://localhost:5173"]


def _get_db() -> AppDatabase:
    db_override = os.environ.get("INDUSTRIAL_QC_DB_PATH")
    if db_override:
        return AppDatabase(Path(db_override))
    if Path(RESULTS_DIR) != (BACKEND_DIR / "results"):
        return AppDatabase(Path(RESULTS_DIR) / "qc_app.db")
    if "app_db" not in _services:
        _services["app_db"] = AppDatabase(DEFAULT_DB_PATH)
    return _services["app_db"]


def _initialize_services(config: AppRuntimeConfig | None = None) -> dict:
    """Initialize governance-enforced backend services (fail closed by default)."""
    cfg = config or AppRuntimeConfig.from_env(default_mode=RuntimeMode.CLEAN_RESEARCH)
    registry_path_env = os.environ.get("INDUSTRIAL_QC_REGISTRY_PATH")
    if registry_path_env:
        reg_path = Path(registry_path_env)
    elif cfg.mode == RuntimeMode.APPLICATION_DEMO:
        reg_path = APPLICATION_REGISTRY_PATH
    else:
        reg_path = None

    creg = CanonicalModelRegistry(
        registry_path=reg_path,
        mode=cfg.mode,
        max_resident_models=1,
        device_policy=cfg.device_policy,
    )
    _services.clear()
    _services["config"] = cfg
    _services["canonical_registry"] = creg
    _services["report_gen"] = ReportGenerator()
    _services["registry"] = (
        ModelRegistry(mode=cfg.mode, registry_path=reg_path, device_policy=cfg.device_policy)
        if cfg.mode == RuntimeMode.LEGACY_DEMO
        else None
    )
    db_path = (
        Path(os.environ["INDUSTRIAL_QC_DB_PATH"])
        if os.environ.get("INDUSTRIAL_QC_DB_PATH")
        else (Path(RESULTS_DIR) / "qc_app.db" if Path(RESULTS_DIR) != (BACKEND_DIR / "results") else DEFAULT_DB_PATH)
    )
    _services["app_db"] = AppDatabase(db_path)
    _services["pipeline"] = None
    _services["application_demo_ready"] = False
    _services["pipeline_error"] = None

    if cfg.mode == RuntimeMode.APPLICATION_DEMO:
        all_ids = creg.list_model_ids(include_excluded=False)
        pc_ids = [mid for mid in all_ids if creg.get_entry(mid)["model_family"] == "patchcore"]
        yolo_ids = [mid for mid in all_ids if creg.get_entry(mid)["model_family"] == "yolo"]
        if pc_ids or yolo_ids:
            _services["application_demo_ready"] = True
            log.info(
                "API starting in explicit APPLICATION_DEMO mode (%d PatchCore, %d YOLO frozen benchmark models registered).",
                len(pc_ids),
                len(yolo_ids),
            )
        else:
            _services["pipeline_error"] = "APPLICATION_DEMO active, but no frozen benchmark models found in application registry."
            log.warning("%s", _services["pipeline_error"])
    elif cfg.mode == RuntimeMode.LEGACY_DEMO:
        log.warning("API starting in EXPLICIT LEGACY_DEMO mode (not eligible for clean research claims).")
        _services["pipeline"] = HybridInspectionPipeline(
            mode=RuntimeMode.LEGACY_DEMO,
            yolo_model_id=cfg.yolo_model_id,
            registry=creg,
            device_policy=cfg.device_policy,
        )
    else:
        if cfg.protocol and cfg.yolo_model_id:
            _services["pipeline"] = HybridInspectionPipeline(
                mode=RuntimeMode.CLEAN_RESEARCH,
                protocol=cfg.protocol,
                yolo_model_id=cfg.yolo_model_id,
                patchcore_models=cfg.patchcore_models,
                threshold_artifacts=cfg.threshold_artifacts,
                scaler_artifacts=cfg.scaler_artifacts,
                registry=creg,
                device_policy=cfg.device_policy,
            )
        else:
            _services["pipeline_error"] = (
                "CLEAN_RESEARCH mode active without configured approved protocol and clean bundle IDs; "
                "failing closed (legacy artifacts rejected)."
            )
            log.info("%s", _services["pipeline_error"])
    return _services


@asynccontextmanager
async def lifespan(app: FastAPI):
    log.info("Industrial AI QC API — Starting up with CanonicalModelRegistry governance")
    _initialize_services()
    yield
    creg: CanonicalModelRegistry | None = _services.get("canonical_registry")
    if creg is not None:
        creg.clear_cache()
    _services.clear()


app = FastAPI(
    title="Industrial AI QC API",
    version="2.3.0",
    description=(
        "Hybrid industrial visual inspection system governed by CanonicalModelRegistry "
        "(fail-closed CLEAN_RESEARCH default, explicit APPLICATION_DEMO using configs/application_model_registry.json, "
        "and explicit LEGACY_DEMO opt-in)."
    ),
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=_get_allowed_origins(),
    allow_credentials=False,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["Content-Type", "Authorization"],
)
app.include_router(yolo_router)


@app.get("/health", tags=["System"])
def health():
    if "canonical_registry" not in _services:
        _initialize_services()
    cfg: AppRuntimeConfig = _services["config"]
    creg: CanonicalModelRegistry = _services["canonical_registry"]
    pipeline = _services.get("pipeline")
    app_demo_ready = bool(_services.get("application_demo_ready"))
    residency = creg.get_residency_status()
    gpu_probe = check_gpu_operational()

    if cfg.mode == RuntimeMode.APPLICATION_DEMO:
        all_entries = [creg.get_entry(mid) for mid in creg.list_model_ids(include_excluded=False)]
        yolo_ready = any(e["model_family"] == "yolo" for e in all_entries)
        patchcore_ready = any(e["model_family"] == "patchcore" for e in all_entries)
        pipeline_ready = app_demo_ready and (yolo_ready or patchcore_ready)
        status_str = "healthy" if pipeline_ready else "degraded"
    elif cfg.mode == RuntimeMode.LEGACY_DEMO:
        pipeline_ready = pipeline is not None
        yolo_ready = pipeline_ready
        patchcore_ready = pipeline_ready
        status_str = "healthy" if pipeline_ready else "degraded"
    else:
        pipeline_ready = pipeline is not None
        yolo_ready = bool(pipeline_ready and cfg.yolo_model_id)
        patchcore_ready = bool(pipeline_ready and cfg.patchcore_models)
        status_str = "healthy" if pipeline_ready else "fail_closed_unconfigured"

    return {
        "status": status_str,
        "backend_reachable": True,
        "api_healthy": True,
        "pipeline_ready": pipeline_ready,
        "yolo_ready": yolo_ready,
        "patchcore_ready": patchcore_ready,
        "gpu_available": gpu_probe["gpu_available"],
        "gpu_inference_operational": gpu_probe["gpu_inference_operational"],
        "gpu_device_name": gpu_probe["gpu_device_name"],
        "free_vram_mb": gpu_probe["free_vram_mb"],
        "selected_model_loaded": residency["resident_model_ids"],
        "runtime_mode": cfg.mode.value,
        "benchmark_demo_mode": cfg.mode == RuntimeMode.APPLICATION_DEMO,
        "benchmark_disclosure": (
            "Benchmark models (YOLO11s Protocol B, PatchCore A1/A2) loaded via separate application registry for demonstration."
            if cfg.mode == RuntimeMode.APPLICATION_DEMO
            else None
        ),
        "auth_mode": "dev_localstorage_only",
        "protocol": PROTOCOL_A2 if cfg.mode == RuntimeMode.APPLICATION_DEMO else cfg.protocol,
        "detail": _services.get("pipeline_error"),
        "max_upload_bytes": get_max_upload_bytes(),
        "residency": residency,
        "version": "2.3.0",
    }


@app.get("/categories", tags=["System"])
def list_categories():
    if "canonical_registry" not in _services:
        _initialize_services()
    cfg: AppRuntimeConfig = _services["config"]
    creg: CanonicalModelRegistry = _services["canonical_registry"]
    cat_payload = list_application_categories(
        creg,
        mode=cfg.mode,
        patchcore_models_cfg=cfg.patchcore_models,
        threshold_artifacts_cfg=cfg.threshold_artifacts,
        allow_threshold_free=cfg.allow_threshold_free,
        protocol=cfg.protocol,
    )
    return {
        "runtime_mode": cfg.mode.value,
        "protocol": PROTOCOL_A2 if cfg.mode == RuntimeMode.APPLICATION_DEMO else cfg.protocol,
        "benchmark_demo_mode": cfg.mode == RuntimeMode.APPLICATION_DEMO,
        "total": cat_payload["total"],
        "available_count": cat_payload["available_count"],
        "categories": cat_payload["categories"],
    }


@app.get("/models", tags=["System"])
def list_models():
    if "canonical_registry" not in _services:
        _initialize_services()
    cfg: AppRuntimeConfig = _services["config"]
    creg: CanonicalModelRegistry = _services["canonical_registry"]
    yolos = list_application_yolo_models(creg, mode=cfg.mode, protocol=cfg.protocol)
    patchcore_protocols: list[dict] = []
    if cfg.mode == RuntimeMode.APPLICATION_DEMO:
        patchcore_protocols = [
            {
                "protocol": PROTOCOL_A2,
                "label": "Protocol A2 (Normal-Only Calibrated, 14 categories; Toothbrush uncalibrated)",
                "threshold_free_only": False,
            },
            {
                "protocol": PROTOCOL_A1,
                "label": "Protocol A1 (Threshold-Free Reference, all 15 categories)",
                "threshold_free_only": True,
            },
        ]
    elif cfg.protocol:
        patchcore_protocols = [
            {"protocol": cfg.protocol, "label": cfg.protocol, "threshold_free_only": cfg.allow_threshold_free}
        ]
    return {
        "runtime_mode": cfg.mode.value,
        "benchmark_demo_mode": cfg.mode == RuntimeMode.APPLICATION_DEMO,
        "yolo_models": yolos,
        "patchcore_protocols": patchcore_protocols,
    }


@app.post("/inspect", tags=["Inspection"])
async def inspect_image(
    category: Optional[str] = Query(None, description="Product category to inspect (e.g. bottle, leather, cable)."),
    patchcore_protocol: Optional[str] = Query(
        PROTOCOL_A2,
        description="PatchCore protocol (A2 calibrated, A1 threshold-free, or NONE).",
    ),
    yolo_model_id: Optional[str] = Query(
        None,
        description="Explicit registered YOLO model_id (e.g. seed 42/123/456); never auto-picked.",
    ),
    file: UploadFile = File(..., description="PNG or JPEG image file to inspect"),
):
    if "canonical_registry" not in _services:
        _initialize_services()

    cfg: AppRuntimeConfig = _services["config"]
    creg: CanonicalModelRegistry = _services["canonical_registry"]
    pipeline: HybridInspectionPipeline | None = _services.get("pipeline")
    app_demo_ready = bool(_services.get("application_demo_ready"))

    if cfg.mode == RuntimeMode.CLEAN_RESEARCH and pipeline is None:
        raise HTTPException(
            status_code=403,
            detail=_services.get("pipeline_error")
            or "CLEAN_RESEARCH mode requires approved protocol and verified clean bundles (fail closed).",
        )
    if cfg.mode == RuntimeMode.APPLICATION_DEMO and not app_demo_ready:
        raise HTTPException(
            status_code=503,
            detail=_services.get("pipeline_error") or "Application demo registry is unavailable.",
        )

    if category is None or not str(category).strip():
        raise HTTPException(status_code=400, detail="The 'category' query parameter is required.")

    cat = category.lower().strip()
    if cat not in MVTEC_CATEGORIES:
        raise HTTPException(
            status_code=422,
            detail=f"Unknown category '{cat}'. Allowed: {sorted(MVTEC_CATEGORIES)}",
        )

    staged_path: Path | None = None
    try:
        staged_path, safe_filename, _mime, _dims = await validate_and_stage_upload(
            file, stage_dir=UPLOADS_DIR
        )

        if cfg.mode == RuntimeMode.APPLICATION_DEMO:
            eff_pc_proto = (patchcore_protocol or PROTOCOL_A2).strip()
            if eff_pc_proto == "NONE" and not (yolo_model_id and yolo_model_id.strip()):
                raise HTTPException(
                    status_code=400,
                    detail="Select at least PatchCore (A1/A2) or an explicit YOLO model_id to inspect.",
                )
            response_data = run_application_demo_inspection(
                image_path=staged_path,
                original_filename=safe_filename,
                category=cat,
                patchcore_protocol=eff_pc_proto,
                yolo_model_id=yolo_model_id.strip() if yolo_model_id else None,
                creg=creg,
                device_policy=cfg.device_policy,
            )
            _get_db().insert_inspection(response_data)
            public_payload = {k: v for k, v in response_data.items() if k != "heatmap_relpath"}
            public_payload["report_path"] = f"/reports/{response_data['id']}/markdown"
            return JSONResponse(content=public_payload)

        # Existing CLEAN_RESEARCH / LEGACY_DEMO path preserved for research test harness compatibility
        assert pipeline is not None
        report_gen: ReportGenerator = _services["report_gen"]
        result_dict = pipeline.inspect(
            image_path=str(staged_path),
            category=cat,
            output_dir=str(RESULTS_DIR / "heatmaps"),
        )
        if result_dict.get("status") == "ERROR":
            raise HTTPException(status_code=500, detail=sanitize_error_message(result_dict.get("message")))

        heatmap_base64 = None
        pc_data = result_dict.get("patchcore", {})
        gradcam_path = pc_data.get("heatmap_path")
        ins_id = f"ins-{uuid.uuid4().hex[:12]}"
        heatmap_relpath = None
        if gradcam_path and os.path.exists(gradcam_path):
            raw_hp = Path(gradcam_path).read_bytes()
            heatmap_base64 = base64.b64encode(raw_hp).decode("utf-8")
            heatmap_relpath = f"{ins_id}.png"
            (APP_HEATMAPS_DIR / heatmap_relpath).write_bytes(raw_hp)

        report_gen.generate(result_dict, str(staged_path))
        response_data = {
            "id": ins_id,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "filename": safe_filename,
            "category": cat,
            "status": result_dict.get("status"),
            "defect_type": result_dict.get("defect_classification"),
            "confidence": result_dict.get("confidence_score"),
            "anomaly_score": pc_data.get("normalized_score"),
            "raw_anomaly_score": pc_data.get("raw_score"),
            "threshold": pc_data.get("threshold"),
            "calibration_status": pc_data.get("calibration_status"),
            "processing_time_s": result_dict.get("processing_time_s"),
            "yolo_detections": result_dict.get("yolo_detections", []),
            "report_path": f"/reports/{ins_id}/markdown",
            "heatmap_base64": heatmap_base64,
            "heatmap_relpath": heatmap_relpath,
            "runtime_mode": result_dict.get("runtime_mode"),
            "benchmark_demo_mode": False,
            "model_id": result_dict.get("model_id"),
            "patchcore_model_id": result_dict.get("model_id"),
            "patchcore_protocol": result_dict.get("protocol"),
            "model_family": result_dict.get("model_family"),
            "checkpoint_sha256": result_dict.get("checkpoint_sha256"),
            "protocol": result_dict.get("protocol"),
            "preprocessing_configuration_id": result_dict.get("preprocessing_configuration_id"),
            "calibration_artifact_id": result_dict.get("calibration_artifact_id"),
            "device": result_dict.get("device"),
            "yolo_provenance": result_dict.get("yolo_provenance"),
            "legacy_research_prohibited": cfg.mode == RuntimeMode.LEGACY_DEMO,
        }
        _get_db().insert_inspection(response_data)
        public_payload = {k: v for k, v in response_data.items() if k != "heatmap_relpath"}
        return JSONResponse(content=public_payload)

    except UploadValidationError as exc:
        raise HTTPException(status_code=exc.status_code, detail=sanitize_error_message(exc.message)) from exc
    except HTTPException:
        raise
    except (QuarantinedArtifactError, RegistryIntegrityError) as exc:
        raise HTTPException(status_code=403, detail=sanitize_error_message(exc)) from exc
    except (KeyError, FileNotFoundError) as exc:
        raise HTTPException(status_code=404, detail=sanitize_error_message(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=sanitize_error_message(exc)) from exc
    except Exception as exc:
        log.exception("Unexpected error during inspection")
        return JSONResponse(
            status_code=500,
            content={"detail": sanitize_error_message(exc), "category": cat},
        )
    finally:
        if staged_path is not None:
            staged_path.unlink(missing_ok=True)


@app.get("/history", tags=["Persistence"])
def get_history(
    search: Optional[str] = Query(None),
    category: Optional[str] = Query("all"),
    status: Optional[str] = Query("all"),
    days: Optional[int] = Query(None, ge=1, le=3650),
    page: int = Query(1, ge=1),
    page_size: int = Query(50, ge=1, le=200),
):
    return _get_db().list_inspections(
        search=search,
        category=category,
        status=status,
        days=days,
        page=page,
        page_size=page_size,
        include_heatmap=False,
    )


@app.get("/reports", tags=["Persistence"])
def get_reports(
    search: Optional[str] = Query(None),
    category: Optional[str] = Query("all"),
    status: Optional[str] = Query("all"),
    days: Optional[int] = Query(None, ge=1, le=3650),
    page: int = Query(1, ge=1),
    page_size: int = Query(50, ge=1, le=200),
):
    return _get_db().list_inspections(
        search=search,
        category=category,
        status=status,
        days=days,
        page=page,
        page_size=page_size,
        include_heatmap=True,
    )


@app.get("/reports/{inspection_id}", tags=["Persistence"])
def get_report_detail(inspection_id: str):
    rec = _get_db().get_inspection(inspection_id, include_heatmap=True)
    if rec is None:
        raise HTTPException(status_code=404, detail=f"Inspection '{inspection_id}' not found.")
    return rec


@app.get("/reports/{inspection_id}/markdown", tags=["Persistence"])
def get_report_markdown(inspection_id: str):
    db = _get_db()
    rec = db.get_inspection(inspection_id, include_heatmap=False)
    if rec is None:
        raise HTTPException(status_code=404, detail=f"Inspection '{inspection_id}' not found.")
    return PlainTextResponse(content=db.render_markdown_report(rec), media_type="text/markdown")


@app.get("/analytics", tags=["Persistence"])
def get_analytics(
    days: int = Query(30, ge=1, le=365),
    category: Optional[str] = Query("all"),
):
    return _get_db().compute_analytics(days=days, category=category)
