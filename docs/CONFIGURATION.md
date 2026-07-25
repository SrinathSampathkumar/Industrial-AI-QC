# Configuration Guide — Industrial AI Quality Control

> How to configure, extend, and manage all configurable components of the system.

---

## Overview

The system is intentionally designed so that **all configuration lives in data files, not in Python source code**. To change a threshold, swap a model, or add a new category, you only need to update the relevant file — no code changes are required.

---

## 1. YOLO Model Weight Paths

**File:** `configs/yolo_models.yaml`

```yaml
# YOLO Model Weight Paths
# Paths are relative to the project root.

pretrained: "yolo11n.pt"
finetuned: "runs/detect/runs/msme_defect_detection-3/weights/best.pt"
```

### Purpose

This file is the single source of truth for YOLO weight paths. It is read by:
- `backend/yolo_api.py` — the `/yolo/inspect` endpoint
- `scripts/testing/compare_yolo_models.py` — benchmarking

### Changing the YOLO Model

To point the API to a new YOLO model:

1. Train or obtain new weights (e.g., `models/checkpoints/best_v2.pt`).
2. Update `configs/yolo_models.yaml`:
   ```yaml
   finetuned: "models/checkpoints/best_v2.pt"
   ```
3. Restart the API server. No Python changes required.

The primary hybrid pipeline (`HybridInspectionPipeline`) loads YOLO weights from `models/checkpoints/best_masks_v1.pt` by default. To change this:
- Pass the new path to `HybridInspectionPipeline(yolo_weights_path="path/to/new.pt")` in `backend/app.py` during the lifespan startup.

---

## 2. PatchCore Thresholds

**File:** `models/thresholds/thresholds.json`

```json
{
  "bottle": {
    "threshold": 0.3213,
    "best_f1": 1.0,
    "min_score": 0.2282,
    "max_score": 1.0,
    "validation_images": 83,
    "optimized_on": "2026-07-25 13:56:46"
  },
  "cable": {
    "threshold": 0.4937,
    "best_f1": 0.9677,
    ...
  }
}
```

### Purpose

Stores the **F1-optimized decision threshold** for each category. When `ModelRegistry.get_threshold(category)` is called, it reads from this file (lazily loaded and cached).

The `threshold` field is the only value read at inference time. The other fields (`best_f1`, `min_score`, `max_score`, `validation_images`, `optimized_on`) are metadata for reference.

### Current Thresholds

| Category | Threshold | Best F1 |
|---|---|---|
| bottle | 0.3213 | 1.0000 |
| cable | 0.4937 | 0.9677 |
| capsule | 0.4995 | 0.9820 |
| carpet | 0.4937 | 0.9773 |
| grid | 0.4967 | 0.9825 |
| hazelnut | 0.4085 | 1.0000 |
| leather | 0.3507 | 1.0000 |
| metal_nut | 0.4383 | 1.0000 |
| pill | 0.5001 | 0.9609 |
| screw | 0.4954 | 0.9633 |
| tile | 0.4654 | 1.0000 |
| toothbrush | 0.4888 | 0.9524 |
| transistor | 0.4099 | 0.9487 |
| wood | 0.4807 | 0.9748 |
| zipper | 0.4841 | 0.9833 |

### Manually Adjusting a Threshold

Edit `thresholds.json` and change the `threshold` value. The change takes effect on the **next API server startup** (the file is lazily loaded once per process).

> **Warning:** Lowering the threshold increases recall but reduces precision (more false positives). Raising it increases precision but increases false negatives. Re-run `optimize_thresholds.py` rather than guessing.

### Re-optimizing Thresholds

```bash
python scripts/training/optimize_thresholds.py --category bottle
```

This script sweeps the threshold in steps, computes F1 at each step, and writes the optimal value back to `thresholds.json`.

---

## 3. PatchCore Model Checkpoints

**Directory:** `models/patchcore/<category>/`

```
models/patchcore/
├── bottle/
│   └── Patchcore/
│       └── MVTecAD/
│           └── bottle/
│               └── v1/
│                   └── weights/
│                       └── lightning/
│                           └── model.ckpt   ← checkpoint used at inference
├── cable/ ...
└── zipper/
```

### Version Selection

The `ModelRegistry._resolve_latest_checkpoint()` helper automatically selects the **highest-numbered `v*` folder**. If you retrain a model, the new checkpoint will appear as `v2/`, `v3/`, etc. and will be automatically picked up on the next API restart — no configuration change needed.

### Backing Up a Checkpoint

Before retraining, copy the current `v*` folder to a backup location, or rename it. The registry will skip renamed folders.

---

## 4. Score Scalers

**Directory:** `models/scalers/`

```
models/scalers/
├── bottle_scaler.pkl
├── cable_scaler.pkl
...
└── zipper_scaler.pkl
```

Each `.pkl` file contains a fitted `sklearn.preprocessing.MinMaxScaler` that transforms the raw PatchCore score (approximately 0–1) to a 0–100 normalized scale.

### Regenerating Scalers

After retraining a model for a category, regenerate its scaler:

```bash
python scripts/training/generate_scalers.py --category bottle
```

This runs inference on the training and test images, fits a new MinMax scaler, and overwrites `models/scalers/bottle_scaler.pkl`.

---

## 5. Upload and Results Directories

These directories are created automatically at startup if they do not exist. No manual configuration is required.

| Directory | Created by | Purpose |
|---|---|---|
| `backend/uploads/` | `app.py` module-level code | Temporary upload storage (files deleted after processing) |
| `backend/results/` | `app.py` module-level code | Persisted result JSONs |
| `backend/results/heatmaps/` | `app.py` module-level code | Anomaly heatmap PNGs |

To change the upload or results path, update the constants in `backend/app.py`:

```python
UPLOADS_DIR = BACKEND_DIR / "uploads"   # Change this path
RESULTS_DIR = BACKEND_DIR / "results"   # Change this path
```

---

## 6. Upload Size Limit

**File:** `backend/app.py`

```python
MAX_UPLOAD_BYTES: int = 32 * 1024 * 1024   # 32 MB
```

Change this constant to adjust the maximum allowed upload size. No restart of the process loop required — the constant is read per-request.

---

## 7. Allowed File Extensions

**File:** `backend/app.py`

```python
ALLOWED_EXTENSIONS: set[str] = {".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".tif", ".webp"}
```

Add or remove extensions here. The check is case-insensitive (extensions are lowercased before comparison).

---

## 8. Adding a New Category

To add support for a new product category beyond the 15 MVTec categories:

1. **Prepare dataset** — Organize images into `datasets/<new_category>/train/good/` and `datasets/<new_category>/test/<defect_type>/`.

2. **Train PatchCore:**
   ```bash
   python scripts/training/train_patchcore.py --category new_category
   ```
   The checkpoint is saved to `models/patchcore/new_category/`.

3. **Optimize threshold:**
   ```bash
   python scripts/training/optimize_thresholds.py --category new_category
   ```
   Appends the new category entry to `models/thresholds/thresholds.json`.

4. **Generate score scaler:**
   ```bash
   python scripts/training/generate_scalers.py --category new_category
   ```
   Saves `models/scalers/new_category_scaler.pkl`.

5. **Restart the API.** The new category will appear in `GET /categories` automatically — no code changes required.

---

## 9. Logging Level

Logging is configured per-module using Python's standard `logging` module. To enable debug output for development:

```bash
# Set environment variable before starting the API
set LOG_LEVEL=DEBUG   # Windows
export LOG_LEVEL=DEBUG  # Linux/macOS
```

Or programmatically at the top of any script:
```python
import logging
logging.basicConfig(level=logging.DEBUG)
```

At `DEBUG` level, per-frame inference logs and GradCAM diagnostics are visible. At `INFO` level (default), only startup messages, model loads, and inspection summaries are shown.

---

## 10. CORS Configuration

**File:** `backend/app.py`

```python
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],     # Restrict this before production deployment
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
```

To restrict CORS to a specific frontend origin:
```python
allow_origins=["http://localhost:3000", "https://your-frontend.com"]
```
