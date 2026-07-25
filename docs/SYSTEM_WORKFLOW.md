# System Workflow — Industrial AI Quality Control

> Complete end-to-end description of every stage in the inspection pipeline.

---

## Overview

The system follows a linear, staged pipeline. Each stage has a clearly defined input, output, and failure behaviour. The overall design principle is **fail fast**: the pipeline exits as early as possible. For normal (PASS) images, YOLO is never invoked.

```
User Upload
    │
    ▼
FastAPI Request Handler
    │
    ▼
Input Validation (extension, size, category)
    │
    ▼
Secure File Storage (UUID filename)
    │
    ▼
HybridInspectionPipeline.inspect()
    │
    ├── ModelRegistry.load(category)    ←── Singleton cache
    │
    ▼
PatchCore Inference
    │
    ├── PASS? ──────────────────────────────────────────────┐
    │                                                        │
    ▼ FAIL                                                   │
YOLO11 Inference                                            │
    │                                                        │
    ▼                                                        │
Decision Logic (best defect class, confidence)              │
    │                                                        │
    ▼                                                        │
Heatmap Generation                                          │
    │                                                        │
    ▼                                                        │
Markdown Report Generation                                  │
    │                                                        │
    ▼                                                        │
JSON Response  ◄────────────────────────────────────────────┘
```

---

## Stage 1 — User Upload

**Entry point:** `POST /inspect?category=<category>`

The user submits:
- A **product category** (query parameter) — e.g., `bottle`, `leather`, `cable`.
- An **image file** (multipart/form-data) — JPG, PNG, BMP, TIFF, or WebP.

The category selects which PatchCore model and threshold will be used for this inspection.

---

## Stage 2 — FastAPI Request Handler

**File:** `backend/app.py`

The FastAPI endpoint performs three validation steps before any AI model is invoked:

1. **Category Validation** — Checks that the requested category has a trained PatchCore model in the `ModelRegistry`. Returns HTTP 422 if the category is unknown.

2. **Extension Validation** — Rejects files with unsupported extensions (allows `.jpg`, `.jpeg`, `.png`, `.bmp`, `.tiff`, `.tif`, `.webp`). Returns HTTP 415.

3. **Size Validation** — Rejects files larger than 32 MB. Returns HTTP 413.

If all checks pass, the file is saved to `backend/uploads/` with a **UUID4-based filename** (e.g., `3f8a1b2c...d7e4.png`). The original filename is retained for reporting only, not used for I/O, preventing path traversal attacks.

---

## Stage 3 — Model Loading (Model Registry)

**File:** `scripts/registry/model_registry.py`

`ModelRegistry` is a **singleton** — it is instantiated once at API startup and reused for the lifetime of the process.

When a category is requested for the first time:
1. `_resolve_latest_checkpoint(category)` scans `models/patchcore/<category>/Patchcore/MVTecAD/<category>/v*/` and selects the highest-numbered version.
2. `Patchcore.load_from_checkpoint()` loads the Lightning checkpoint onto the available device (CUDA if present, CPU otherwise).
3. The loaded model is cached in `_models[category]` for all subsequent requests — disk I/O only happens once per category per process lifecycle.

On subsequent calls for the same category, the cached model is returned immediately.

**Threshold loading** follows the same lazy pattern: `thresholds.json` is read from disk once on first access and cached in `_threshold_data`.

---

## Stage 4 — PatchCore Inference

**File:** `scripts/inference/inference_patchcore.py`

PatchCore is a **memory-bank-based** anomaly detection model. It stores patch-level features from normal training images and computes the nearest-neighbor distance to these stored features at inference time.

### Steps

1. **Image Loading** — OpenCV reads the image as BGR, converts to RGB.
2. **Transform Pipeline** — Applied to the PIL image:
   - `ToImage()` → `ToDtype(float32, scale=True)` → `Resize(256×256)` → `Normalize(ImageNet mean/std)`
3. **Device Placement** — The tensor is moved to the same device as the loaded model (`next(model.parameters()).device`).
4. **Inference** — The model's built-in pre-processor is temporarily disabled (a custom transform is used instead). `torch.no_grad()` context ensures no gradient computation. The pre-processor is always restored after inference via `try/finally`.
5. **Score Extraction** — `output.pred_score` is the raw anomaly score (float in approximately 0–1).
6. **Threshold Comparison** — `raw_score >= threshold` → `"Anomaly"`, else `"Normal"`.
7. **Score Normalization** — `ScoreScaler` applies a per-category MinMax scaler to convert the raw score to a 0–100 scale for human-readable reporting.
8. **Heatmap Generation** — The `output.anomaly_map` tensor is normalized, resized to the original image resolution, coloured with `COLORMAP_JET`, and blended with the original image. Saved as PNG to `backend/results/heatmaps/<category>/`.

### Output (PatchCore result dict)

```python
{
    "category": "bottle",
    "defect_type": "good" | "anomaly" | "<subdir_name>",
    "prediction": "Normal" | "Anomaly",
    "raw_score": 0.7841,
    "normalized_score": 87.23,
    "threshold": 0.3213,
    "heatmap_path": "backend/results/heatmaps/bottle/bottle_anomaly_xxx.png"
}
```

---

## Stage 5 — Early Exit: PASS

**File:** `scripts/inference/yolo_patchcore_pipeline.py`

If `pc_result["prediction"] == "Normal"`, the pipeline **returns immediately**:

```python
{
    "status": "PASS",
    "category": category,
    "defect_classification": "None",
    "confidence_score": 1.0,
    "patchcore": pc_result,
    "yolo_detections": [],
    "processing_time_s": ...
}
```

YOLO is never called. This is a key performance optimization — PASS images (the majority in a functioning production line) are processed as quickly as possible.

---

## Stage 6 — YOLO11 Inference (FAIL path only)

**File:** `scripts/inference/yolo_patchcore_pipeline.py` + `scripts/inference/yolo_detector.py`

When PatchCore detects an anomaly, YOLO11 is invoked to classify the specific defect type and localize it with a bounding box.

### Steps

1. **Inference** — `self.yolo_model.predict(source=image_path, conf=0.20, verbose=False)` runs the 73-class YOLO11 model.
2. **Category Filtering** — Only detections whose class name starts with `<category>__` are accepted. This prevents false cross-category matches (e.g., a `cable__` class being reported for a `bottle` inspection).
3. **Best Detection Selection** — The detection with the highest confidence score is selected as `best_defect`.
4. **Defect Name Extraction** — The category prefix is stripped: `bottle__broken_large` → `broken_large`.

### YOLO detection dict (per detection)

```python
{
    "class": "broken_large",
    "class_full": "bottle__broken_large",
    "confidence": 0.8723,
    "bbox": [124.5, 87.3, 298.1, 312.4],
    "bbox_area": 40892.1
}
```

---

## Stage 7 — Decision Logic

**File:** `scripts/inference/yolo_patchcore_pipeline.py`

After both models have run, the final result is assembled:

| Condition | `status` | `defect_classification` | `confidence_score` |
|---|---|---|---|
| PatchCore = Normal | `"PASS"` | `"None"` | `1.0` |
| PatchCore = Anomaly, YOLO detects defect | `"FAIL"` | YOLO class name | YOLO confidence |
| PatchCore = Anomaly, YOLO finds nothing | `"FAIL"` | `"None"` | normalized PatchCore score / 100 |

For uploaded images, if YOLO finds a matching detection, the `defect_type` field in the PatchCore result is overridden with the YOLO-predicted class. This ensures every field in the response is model-derived.

---

## Stage 8 — Heatmap Generation

**File:** `scripts/inference/inference_patchcore.py` → `generate_heatmap()`

The anomaly map tensor from PatchCore is:
1. Squeezed and moved to CPU as a NumPy array.
2. Normalized to [0, 1] by subtracting the minimum and dividing by the range.
3. Multiplied by 255 and cast to `uint8`.
4. Resized to the original image resolution using `cv2.INTER_LINEAR`.
5. Coloured with `cv2.COLORMAP_JET` (blue = normal, red = anomalous).
6. Blended with the original BGR image at alpha=0.6 (original) / 0.4 (heatmap).
7. Saved as a PNG file named `<category>_<defect_type>_<original_filename>.png`.

The heatmap path is returned in the result dict and base64-encoded for embedding in the JSON API response.

---

## Stage 9 — Markdown Report Generation

**File:** `scripts/inference/report_generator.py`

`ReportGenerator.generate()` receives the complete pipeline result dictionary and produces a structured Markdown report containing:

- Inspection metadata (timestamp, category, filename)
- Verdict (PASS / FAIL) with visual emphasis
- PatchCore scores (raw, normalized, threshold)
- YOLO detections table (class, confidence, bounding box)
- Processing time

Reports are saved to `backend/results/inspections/`.

---

## Stage 10 — JSON Response

**File:** `backend/app.py`

The final structured JSON is assembled from all pipeline outputs:

```json
{
  "filename": "<original filename>",
  "category": "<category>",
  "status": "PASS" | "FAIL",
  "defect_type": "<yolo class or 'None'>",
  "confidence": <float 0-1>,
  "anomaly_score": <normalized 0-100>,
  "raw_anomaly_score": <float 0-1>,
  "threshold": <float>,
  "processing_time_s": <float>,
  "yolo_detections": [...],
  "report_path": "<path to .md report>",
  "heatmap_base64": "<base64 PNG>"
}
```

The result is also persisted to `backend/results/result_<uuid>.json` for audit purposes. The temporary upload file is deleted in the `finally` block regardless of success or failure.

---

## Error Handling

| Stage | Error | Response |
|---|---|---|
| Category unknown | HTTP 422 | `detail: "Unknown category..."` |
| File too large | HTTP 413 | `detail: "File too large..."` |
| Unsupported extension | HTTP 415 | `detail: "Unsupported file type..."` |
| Model not found | HTTP 500 | `detail: "No valid checkpoint found..."` |
| PatchCore failure | `status: "ERROR"` | Error message in response body |
| YOLO failure | Graceful degradation | Returns FAIL without YOLO detections |
| Unexpected exception | HTTP 500 | JSON error body with message |
