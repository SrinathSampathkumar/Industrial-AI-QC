# Developer Guide — Industrial AI Quality Control

> Technical reference for developers working on or extending this repository.

---

## Repository Philosophy

The codebase follows these design principles:

1. **Separation of concerns** — AI logic, API logic, training, and utilities are in separate modules.
2. **Singleton registry** — Models are loaded once and cached; no model is loaded more than once per process.
3. **Configuration in data files** — Thresholds, model paths, and YOLO weights are stored in JSON/YAML, not hardcoded.
4. **Fail-fast pipeline** — PASS images exit without running YOLO, minimizing latency on clean products.
5. **Device-agnostic inference** — All tensor operations use `next(model.parameters()).device` for automatic CPU/CUDA routing.

---

## Code Organization

```
scripts/                        ← All AI logic
├── registry/model_registry.py  ← Singleton model cache
├── inference/
│   ├── inference_patchcore.py      ← PatchCore inference function
│   ├── yolo_patchcore_pipeline.py  ← Hybrid pipeline (main entry point)
│   ├── yolo_detector.py            ← YOLO inference wrapper
│   └── report_generator.py         ← Markdown report writer
├── api/
│   ├── predict.py              ← Prediction API wrapper
│   └── category_router.py      ← Category-to-model router
├── training/                   ← All training scripts
├── testing/                    ← Benchmarking and validation
├── dataset_tools/              ← Dataset conversion utilities
└── utils/
    ├── scaler.py               ← Score normalization
    └── list_categories.py      ← CLI category lister

backend/                        ← Web layer only (no AI logic)
├── app.py                      ← Primary FastAPI application
├── live.py                     ← Webcam inference
├── gradcam.py                  ← Activation heatmap engine
└── yolo_api.py                 ← YOLO APIRouter
```

---

## Core Components in Detail

### ModelRegistry (`scripts/registry/model_registry.py`)

The registry is a **singleton** using `__new__` with a class-level `_instance` guard. It provides:

| Method | Description |
|---|---|
| `list_available()` | Scans `models/patchcore/` and returns all category directories |
| `is_trained(category)` | Returns `True` if a valid `model.ckpt` exists for the category |
| `get_threshold(category)` | Returns F1-optimized threshold (lazy-loaded from `thresholds.json`) |
| `get_all_thresholds()` | Returns all thresholds as a dict |
| `load(category)` | Loads and caches the Patchcore model; auto-selects CUDA/CPU |
| `_resolve_latest_checkpoint(category)` | Finds the highest `v*` checkpoint version |
| `_get_threshold_data()` | Lazy-loads `thresholds.json` once per process |

**Key implementation detail:** `_resolve_latest_checkpoint()` sorts version directories by parsing the integer after `v` in the directory name. Adding a new version (e.g., `v2/`) is automatically picked up on the next restart.

---

### HybridInspectionPipeline (`scripts/inference/yolo_patchcore_pipeline.py`)

The central orchestrator. The `inspect()` method:

1. Calls `predict_image()` (PatchCore).
2. If `prediction == "Normal"`, returns PASS immediately — YOLO is **never called**.
3. If `prediction == "Anomaly"`, calls `self.yolo_model.predict()` with `conf=0.20`.
4. Filters detections: only classes starting with `<category>__` are accepted.
5. Assembles the final result dict.

**Adding support for a new detection trigger:** The only place where YOLO is conditionally invoked is lines 139–155 of `yolo_patchcore_pipeline.py`. Any changes to detection logic belong here.

---

### PatchCore Inference (`scripts/inference/inference_patchcore.py`)

Key design choices:

- **Transform pipeline** uses `torchvision.transforms.v2` (not v1) for compatibility with Anomalib 2.5.
- **Pre-processor** is temporarily disabled per-call via `try/finally` to prevent mutating the cached singleton.
- **Device resolution:** `device = next(model.parameters()).device` — always matches the device the model was loaded onto.
- **ScoreScaler** is a module-level singleton (`_scaler = ScoreScaler()`) — `.pkl` files are loaded from disk only once per process.

---

### GradCAM Engine (`backend/gradcam.py`)

`YOLOGradCAM` attaches a PyTorch `register_forward_hook` to the last backbone block (searching for `C2f`, `C3k2`, `C3`, `SPPF`, etc.). On `generate()`:

1. A full YOLO inference pass runs through the wrapped model.
2. The hook captures the activation tensor from the target layer.
3. The mean over the channel dimension produces a 2D spatial heatmap.
4. The heatmap is normalized to [0, 1] and resized to match the input image.

Hook cleanup is handled in `__del__` via `self._hook_handle.remove()`.

---

## Pipeline Data Flow (Types)

```
str (image_path)
    ↓ predict_image()
Dict[str, Any] (pc_result)
    keys: category, defect_type, prediction, raw_score,
          normalized_score, threshold, heatmap_path
    ↓ HybridInspectionPipeline.inspect()
Dict[str, Any] (pipeline_result)
    keys: status, category, defect_classification,
          confidence_score, patchcore, yolo_detections,
          processing_time_s
    ↓ backend/app.py
JSONResponse (response_data)
    keys: filename, category, status, defect_type,
          confidence, anomaly_score, raw_anomaly_score,
          threshold, processing_time_s, yolo_detections,
          report_path, heatmap_base64
```

---

## Adding a New Product Category

This is a data-only operation. No Python code changes are needed.

1. **Organize dataset:**
   ```
   datasets/<new_category>/
   ├── train/good/         ← 200–500 normal images (PNG or JPG)
   └── test/
       ├── good/           ← 20–50 normal test images
       └── <defect_type>/  ← 10–30 images per defect class
   ```

2. **Train PatchCore:**
   ```bash
   python scripts/training/train_patchcore.py --category new_category
   ```

3. **Optimize threshold:**
   ```bash
   python scripts/training/optimize_thresholds.py --category new_category
   ```

4. **Generate scaler:**
   ```bash
   python scripts/training/generate_scalers.py --category new_category
   ```

5. **Restart the API.** The category is auto-discovered by `ModelRegistry.list_available()`.

---

## Replacing a PatchCore Model

To replace the model for an existing category (e.g., after retraining with more data):

1. Train the new model. It will automatically be saved as `v2/` (or the next available version number) in `models/patchcore/<category>/Patchcore/MVTecAD/<category>/`.
2. Re-run threshold optimization and scaler generation.
3. Restart the API. `_resolve_latest_checkpoint()` picks the highest `v*` automatically.
4. To keep the old model as a backup, rename `v1/` to `v1_backup/`. It will be ignored.

---

## Retraining Workflow

### PatchCore (Anomaly Detection)

```bash
# Single category
python scripts/training/train_patchcore.py --category bottle

# All categories
python scripts/training/train_all_categories.py
```

Key hyperparameters (inside `train_patchcore.py`):
- `coreset_ratio` — fraction of patch features to store in the memory bank (default: 0.05)
- `num_neighbors` — K-nearest neighbors for anomaly scoring (default: 9 for toothbrush, 5 for others)
- `backbone` — WideResNet-50-2 (default)
- `layers` — `["layer2", "layer3"]`

### YOLO11 (Defect Classification)

```bash
python scripts/training/train_yolo_masks_v1.py
```

The script trains on `datasets_yolo_masks/` in YOLO format. The best checkpoint is saved to `runs/detect/runs/msme_defect_detection-*/weights/best.pt`. Update `configs/yolo_models.yaml` to point to the new checkpoint.

### Score Scalers

After retraining PatchCore for any category:
```bash
python scripts/training/generate_scalers.py --category <category>
```

### Threshold Optimization

After retraining PatchCore or updating datasets:
```bash
python scripts/training/optimize_thresholds.py --category <category>
```

This performs a grid search over threshold values and writes the best F1 threshold back to `models/thresholds/thresholds.json`.

---

## Updating Thresholds Without Retraining

To manually adjust a threshold (for example, to reduce false positives in a production setting):

1. Open `models/thresholds/thresholds.json`.
2. Locate the category entry.
3. Change the `threshold` value.
4. Restart the API.

> **Note:** `ModelRegistry._get_threshold_data()` loads the file once per process. Changes require an API restart to take effect.

---

## Running Tests and Benchmarks

```bash
# Validate all 15 categories
python scripts/testing/validate_phase1.py

# Run full benchmark suite
python scripts/testing/benchmark_patchcore.py

# Smoke test all categories (one image each)
python scripts/testing/test_all_categories.py

# Compare YOLO models
python scripts/testing/compare_yolo_models.py
```

---

## Logging

All modules use Python's standard `logging` with `logging.getLogger(__name__)`.

- **INFO level (default):** API startup, model loads, inspection summaries.
- **DEBUG level:** Per-image inference details, YOLO prediction calls, GradCAM diagnostics.

To enable DEBUG logging for a specific module during development:
```python
import logging
logging.getLogger("scripts.inference.inference_patchcore").setLevel(logging.DEBUG)
```

---

## Known Implementation Notes

| Location | Note |
|---|---|
| `inference_patchcore.py` | `model.pre_processor = None` is applied per-call via `try/finally` — the cached model is always restored. |
| `model_registry.py` | `_models` and `_threshold_data` are class-level, shared across all instances of the singleton. |
| `model_registry.py` | `weights_only=False` is required because Anomalib Lightning checkpoints pickle custom objects (`anomalib.PrecisionType`). |
| `yolo_patchcore_pipeline.py` | YOLO confidence threshold is fixed at `conf=0.20`. Below this, detections are suppressed by YOLO itself. |
| `app.py` | Uploaded files are deleted in the `finally` block regardless of success or failure. |
| `gradcam.py` | `__del__` removes the forward hook to prevent memory leaks when the `YOLOGradCAM` object is garbage-collected. |
