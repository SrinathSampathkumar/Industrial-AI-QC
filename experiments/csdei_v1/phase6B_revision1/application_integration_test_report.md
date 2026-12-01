# Phase 6B Revision 1 — Application & API Integration Report

**Generated (UTC):** 2026-11-25T16:27:59+00:00

## Enforced Runtime Boundaries
- **`backend/app.py`:** Defaults to fail-closed `CLEAN_RESEARCH` on startup (`/health` -> `fail_closed_unconfigured`, `/inspect` -> HTTP `403`) unless valid clean protocol + bundles are configured, OR explicit `INDUSTRIAL_QC_RUNTIME_MODE=LEGACY_DEMO` is configured. Returns full provenance fields on `/inspect`.
- **`backend/yolo_api.py`:** Removed `configs/yolo_models.yaml` weight shortcut loading. `/yolo/models` & `/yolo/inspect` enforce `CanonicalModelRegistry`, blocking `pretrained`/`finetuned`, `best_masks_v1.pt`, Roboflow 10-class, COCO 80-class, and missing-protocol requests BEFORE `YOLO(...)` executes.
- **`backend/app_patchcore.py`:** Uses `AppRuntimeConfig` + `CanonicalModelRegistry` in `/models/status` and `/inspect`.
- **`backend/live.py`:** Replaced raw `torch.load`, hardcoded `Compose`, and silent `yolo11n.pt` fallback with `initialize_live_models()` backed by `CanonicalModelRegistry` and `build_patchcore_transform()`.
- **`scripts/api/category_router.py` & `scripts/api/predict.py`:** Enforce fail-closed `CLEAN_RESEARCH` default and propagate full provenance.
- **`scripts/inference/inference_patchcore.py`, `yolo_detector.py`, `yolo_patchcore_pipeline.py`:** Removed silent `LEGACY_DEMO` / `yolo11n.pt` defaults and direct weight paths.
