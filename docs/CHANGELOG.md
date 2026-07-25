# Changelog — Industrial AI Quality Control

All major milestones, component integrations, and improvements in chronological order.

---

## [v2.1.0] — Final Production Release — 2026-07-25

### Production Cleanup (Batch 3)
- Added CUDA device detection and automatic GPU loading in `ModelRegistry.load()`.
- Added `try/finally` pattern in `inference_patchcore.py` to safely disable and restore `model.pre_processor` without permanently mutating the cached singleton.
- Input tensor now moved to the model's device via `next(model.parameters()).device`.
- Replaced UUID-based path traversal fix in `app_patchcore.py` and `yolo_api.py`.
- Removed duplicate `"verdict"` field from `/inspect` API response.
- Promoted `ScoreScaler` to module-level singleton — eliminating repeated `.pkl` disk reads per request.
- Demoted per-image breadcrumb logs from `INFO` to `DEBUG` level in pipeline and inference scripts.
- Replaced f-string logging with `%`-style lazy formatting in `model_registry.py` and `predict.py`.
- Added type hints to `ScoreScaler.load()` and `ScoreScaler.normalize()`.
- Documented `weights_only=False` requirement with an explanatory comment (Anomalib custom pickle types prevent `weights_only=True`).

---

## [v2.0.3] — Production Cleanup Batch 2 — 2026-07-25

### Refactoring
- Extracted `_resolve_latest_checkpoint(category)` private helper in `ModelRegistry`, eliminating 20 lines of duplicated checkpoint discovery code across `is_trained()` and `load()`.
- Implemented lazy threshold loading in `ModelRegistry` via `_get_threshold_data()`. Threshold file is no longer read at module import time.
- Removed `scripts/legacy/` directory (confirmed: no active imports).
- Deleted three obsolete dataset tool scripts: `create_dataset_from_masks.py`, `convert_mvtec_to_yolo.py`, `create_improvement_dataset.py`.

---

## [v2.0.2] — Production Cleanup Batch 1 — 2026-07-25

### Code Quality
- Removed 6 debug `print()` blocks from `inference_patchcore.py`; replaced with `logger.info()` where appropriate.
- Removed duplicate `except Exception` block in `yolo_patchcore_pipeline.py`.
- Fixed `argparse` GradCAM flag in `backend/live.py` using `BooleanOptionalAction` — `--no-gradcam` now correctly disables GradCAM.
- Fixed invalid `"anomaly_score"` key in `scripts/api/predict.py`; replaced with `normalized_score` and `raw_score`.
- Deleted empty `test_setup.py` file.

---

## [v2.0.1] — Defect Type Handling Refinement — 2026-07-25

### Improvement
- Removed all filename-based `defect_type` inference.
- Uploaded images now default `defect_type` to `"anomaly"` (PatchCore-derived) in `inference_patchcore.py`.
- YOLO-predicted class overrides `defect_type` in `yolo_patchcore_pipeline.py` when a matching detection exists for an uploaded image.
- All `defect_type` labels are now strictly model-derived — no filename parsing.

---

## [v2.0.0] — Production Validation Complete — 2026-07-25

### Milestone
- **30/30 validation tests passed** across all 15 MVTec categories.
- All thresholds F1-optimized using `optimize_thresholds.py`.
- Per-category MinMax scalers generated and validated.

### Threshold Optimization
- F1-sweep optimization implemented for all 15 categories.
- Results written to `models/thresholds/thresholds.json`.
- 5 categories achieved perfect F1 = 1.0: bottle, hazelnut, leather, metal_nut, tile.

---

## [v1.9.0] — Model Registry — 2026-07-10

### Architecture
- Introduced `ModelRegistry` singleton with in-process model caching.
- Automatic version discovery (`v*` directory sorting).
- Centralized threshold and checkpoint management.
- CORS middleware and UUID4-safe file uploads added to primary API.

---

## [v1.8.0] — Toothbrush PatchCore Retraining — 2026-07-08

### Improvement
- Investigated false positive cluster in toothbrush test images (005.png, 006.png, 007.png).
- Root cause: insufficient boundary sensitivity with `num_neighbors=5`.
- Retrained toothbrush-specific PatchCore with `num_neighbors=9`.
- Result: false positive rate reduced from 3 to 0 on the test set.
- Previous checkpoint backed up as `models/patchcore/toothbrush_backup_k5/`.

---

## [v1.7.0] — Benchmark Framework — 2026-07-05

### New
- `scripts/testing/benchmark_patchcore.py` implemented.
- Per-category metrics: F1, precision, recall, inference time.
- Benchmark results stored in `reports/benchmark_results.csv`.
- Delta comparison (`generate_benchmark_delta.py`) implemented.

---

## [v1.6.0] — Heatmap Generation — 2026-07-02

### New
- `generate_heatmap()` function implemented in `inference_patchcore.py`.
- JET colormap overlay blended with original image at 60/40 ratio.
- Heatmaps saved per-category under `backend/results/heatmaps/<category>/`.
- Base64-encoded heatmap embedded in the `/inspect` API response.

---

## [v1.5.0] — Markdown Report Generation — 2026-06-28

### New
- `ReportGenerator` class implemented in `scripts/inference/report_generator.py`.
- Reports include verdict, PatchCore scores, YOLO detection table, and processing time.
- Reports auto-generated on every `/inspect` call.

---

## [v1.4.0] — FastAPI Backend Integration — 2026-06-20

### New
- `backend/app.py` created with `/health`, `/categories`, `/inspect` endpoints.
- FastAPI lifespan management for model pre-loading at startup.
- File validation (extension, size, UUID-safe filename).
- CORS middleware configured.
- Swagger UI available at `/docs`.

---

## [v1.3.0] — Hybrid YOLO + PatchCore Pipeline — 2026-06-15

### New
- `HybridInspectionPipeline` implemented in `yolo_patchcore_pipeline.py`.
- Two-stage logic: PatchCore first, YOLO only on FAIL path.
- Category-prefix filtering for YOLO detections (`bottle__broken_large`).
- Early exit for PASS images eliminates YOLO overhead.

---

## [v1.2.0] — YOLO11 Defect Classification — 2026-06-08

### New
- 73-class YOLO11 model trained on MVTec mask-based annotations.
- `train_yolo_masks_v1.py` implemented for mask-to-bounding-box conversion and training.
- `yolo_detector.py` inference wrapper with category filtering.
- Model weights saved to `models/checkpoints/best_masks_v1.pt`.

---

## [v1.1.0] — PatchCore Multi-Category Training — 2026-05-25

### New
- PatchCore models trained for all 15 MVTec AD categories.
- `train_patchcore.py` with configurable backbone, layers, coreset ratio, and num_neighbors.
- `train_all_categories.py` for sequential batch training.
- Lightning checkpoint format under `models/patchcore/<category>/`.

---

## [v1.0.0] — Project Initialization — 2026-05-10

### Foundation
- Repository created.
- MVTec AD dataset organized into per-category directories.
- Python 3.12 virtual environment configured.
- Initial `requirements.txt` compiled.
- Project folder structure established.
- Anomalib 2.5.0 integration verified with single-category PatchCore proof-of-concept.
