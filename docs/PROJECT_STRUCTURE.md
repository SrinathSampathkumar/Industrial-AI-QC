# Project Structure — Industrial AI Quality Control

> Complete directory-by-directory reference for the repository.

---

## Root Directory

```
Industrial-AI-QC/
```

The project root contains the top-level configuration files, entry-point scripts, and all major module directories. All absolute path references in the codebase are derived from `Path(__file__).resolve()` relative to each source file, so the project can be cloned to any location without configuration changes.

---

## `backend/` — FastAPI Application Layer

The web-facing layer of the system. Contains the API server, live inference engine, and supporting utilities.

| File | Purpose |
|---|---|
| `app.py` | **Primary production API (v2.1).** Defines `/health`, `/categories`, and `/inspect` endpoints. Handles file validation, UUID-safe uploads, CORS, model pre-loading via FastAPI lifespan, and base64 heatmap embedding. |
| `app_patchcore.py` | Legacy API retained for reference. Defines an older `/inspect` endpoint. Not used by the primary pipeline. |
| `gradcam.py` | EigenCAM-style activation heatmap engine for YOLO. Attaches forward hooks to the last backbone layer, captures activations, and reduces them to a spatial heatmap overlaid on the webcam frame. |
| `live.py` | Real-time webcam inspection. Loads PatchCore + YOLO once at startup, runs YOLO every frame (fast) and PatchCore every N frames (heavy), and draws a HUD overlay with PASS/FAIL verdict, anomaly score, and optional GradCAM overlay. |
| `yolo_api.py` | APIRouter for the `/yolo/inspect` endpoint. Supports model switching between pretrained (`yolo11n.pt`) and fine-tuned weights via `configs/yolo_models.yaml`. |

---

## `scripts/` — Core AI and Processing Scripts

All business logic, model loading, training, and inference lives here.

### `scripts/registry/` — Model Registry

| File | Purpose |
|---|---|
| `model_registry.py` | Singleton registry that discovers, loads, and caches PatchCore models. Implements `_resolve_latest_checkpoint()` helper, lazy threshold loading via `_get_threshold_data()`, and automatic CUDA/CPU device selection. All other components obtain models through this registry. |

### `scripts/inference/` — Inference Pipeline

| File | Purpose |
|---|---|
| `inference_patchcore.py` | Core PatchCore inference function `predict_image()`. Loads the model via `ModelRegistry`, applies the calibrated image transform, runs inference on the correct device, generates anomaly heatmaps, and returns a structured result dictionary. |
| `yolo_patchcore_pipeline.py` | **Hybrid pipeline orchestrator.** `HybridInspectionPipeline.inspect()` is the single integration point: runs PatchCore first, returns PASS immediately on normal images, runs YOLO only on anomalous images, merges results, and returns a unified response dict. |
| `yolo_detector.py` | YOLO inference wrapper. Filters detections by category prefix (`bottle__`, `cable__`, etc.) to prevent cross-category contamination. |
| `report_generator.py` | Generates structured Markdown inspection reports from the pipeline result dictionary. Reports include verdict, scores, YOLO detections table, and metadata. |

### `scripts/api/` — API Logic

| File | Purpose |
|---|---|
| `predict.py` | Clean prediction wrapper for use by `app_patchcore.py`. Validates image path and model availability, calls `route_inspection()`, and formats the response. |
| `category_router.py` | Routes an inspection request to the correct PatchCore model based on the category key. |

### `scripts/training/` — Training Scripts

| File | Purpose |
|---|---|
| `train_patchcore.py` | Train a PatchCore model for a single category using Anomalib's Lightning trainer. Saves the checkpoint under `models/patchcore/<category>/`. |
| `train_all_categories.py` | Batch-trains all 15 MVTec categories sequentially. |
| `retrain_toothbrush.py` | Targeted retraining script for the toothbrush category with `num_neighbors=9` (increased from 5) to improve boundary sensitivity. |
| `optimize_thresholds.py` | Sweeps thresholds on the validation set and saves the F1-optimal threshold per category to `models/thresholds/thresholds.json`. |
| `generate_scalers.py` | Fits per-category MinMax scalers on the validation scores and saves `.pkl` files to `models/scalers/`. |
| `train_yolo_masks_v1.py` | Trains the 73-class YOLO11 defect classification model using mask-based annotations. |
| `train_yolo_masks_v2.py` | Improved YOLO training pipeline (v2). |

### `scripts/testing/` — Validation and Benchmarking

| File | Purpose |
|---|---|
| `validate_phase1.py` | Full Phase 1 validation: runs PatchCore inference across all 15 categories, computes precision/recall/F1, and generates a summary report. |
| `benchmark_patchcore.py` | Comprehensive benchmark suite. Measures inference time, memory usage, and classification metrics per category. |
| `test_all_categories.py` | Smoke tests all 15 categories with a single known-good and known-defect image. |
| `compare_yolo_models.py` | Compares pretrained vs. fine-tuned YOLO model performance on the test set. |
| `generate_raw_predictions.py` | Generates raw score CSV for all test images (used for threshold optimization). |
| `evaluate_benchmark.py` | Processes benchmark CSV output into summary statistics. |
| `generate_benchmark_delta.py` | Computes the delta between two benchmark runs. |

### `scripts/dataset_tools/` — Dataset Preparation

| File | Purpose |
|---|---|
| `create_dataset_from_masks_v2.py` | Converts MVTec ground-truth masks into YOLO-format bounding box annotations. Supports train/val split, class mapping, and data.yaml generation. |

### `scripts/utils/` — Utility Modules

| File | Purpose |
|---|---|
| `scaler.py` | `ScoreScaler` class. Loads per-category MinMax scalers from `models/scalers/` and normalizes raw PatchCore scores to the 0–100 range. Internally caches loaded scalers to avoid repeated disk I/O. |
| `list_categories.py` | CLI tool to list all trained categories detected by the `ModelRegistry`. |

---

## `models/` — Trained Model Artifacts

```
models/
├── patchcore/              ← PatchCore Lightning checkpoints
│   ├── bottle/
│   │   └── Patchcore/MVTecAD/bottle/v1/weights/lightning/model.ckpt
│   ├── cable/  ...
│   └── zipper/
├── checkpoints/
│   └── best_masks_v1.pt    ← Fine-tuned 73-class YOLO11 weights
├── thresholds/
│   └── thresholds.json     ← F1-optimized thresholds (15 categories)
└── scalers/
    └── <category>_scaler.pkl  ← Per-category MinMax score scaler
```

> The full model archive is also available as `models/Industrial_AI_QC_PatchCore_Models.zip`.

---

## `configs/` — Configuration Files

| File | Purpose |
|---|---|
| `yolo_models.yaml` | Defines path aliases for YOLO model weights. Referenced by `yolo_api.py` and `compare_yolo_models.py`. Change paths here to switch model weights without editing Python source. |

---

## `datasets/` — MVTec AD Dataset (Raw)

Organized per the MVTec AD standard:
```
datasets/<category>/
├── train/good/         ← Normal training images
└── test/
    ├── good/           ← Normal test images
    └── <defect_type>/  ← Defective test images per class
```

---

## `datasets_yolo/` and `datasets_yolo_masks/` — YOLO Format Datasets

Converted datasets in YOLO annotation format (`.txt` bounding box files + `data.yaml`). Generated by `scripts/dataset_tools/create_dataset_from_masks_v2.py`.

---

## `reports/` — Generated Reports and Benchmarks

| Item | Description |
|---|---|
| `benchmark_results.csv` | Per-category benchmark (F1, precision, recall, inference time) |
| `benchmark_delta.csv` | Delta between two benchmark runs |
| `raw_predictions.csv` | Per-image anomaly scores from the full test set |
| `yolo_masks_v1_report.md` | YOLO training result report |
| `reports/heatmaps/` | Archived heatmap outputs |
| `reports/inspections/` | Archived inspection Markdown reports |
| `reports/training/` | Training logs and loss curves |

---

## `results/` — Live API Output

Created at runtime by the FastAPI server:

| Directory | Contents |
|---|---|
| `results/heatmaps/<category>/` | Anomaly heatmap PNGs from `/inspect` calls |
| `results/result_<uuid>.json` | Persisted JSON result from each inspection |

---

## `backend/results/` and `backend/uploads/`

Temporary directories used by the running API server:

- `backend/uploads/` — Temporary storage for uploaded images (files are deleted after processing).
- `backend/results/` — Persisted heatmaps and result JSONs.

---

## `tests/` — Unit and Integration Tests

Contains automated test scripts. Currently includes API integration tests and model loading smoke tests.

---

## `notebooks/` — Jupyter Notebooks

Exploratory notebooks used during development for score distribution analysis, threshold tuning experiments, and visualizations.

---

## `docs/` — Documentation

Contains supplementary project documentation files.
