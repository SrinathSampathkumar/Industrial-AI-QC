# API Documentation — Industrial AI Quality Control

> Complete reference for all REST API endpoints.

---

## Base URL

```
http://localhost:8000
```

---

## Interactive Documentation

The API provides two built-in documentation interfaces:

| Interface | URL | Description |
|---|---|---|
| **Swagger UI** | `http://localhost:8000/docs` | Interactive — try requests directly in the browser |
| **ReDoc** | `http://localhost:8000/redoc` | Read-only — cleaner for documentation review |

---

## Available Endpoints

### System Endpoints

#### `GET /health`

Liveness and readiness probe. Returns `200 OK` when models are loaded.

**Response:**
```json
{
  "status": "healthy",
  "pipeline_ready": true,
  "version": "2.1.0"
}
```

| Field | Type | Description |
|---|---|---|
| `status` | string | `"healthy"` or `"loading"` |
| `pipeline_ready` | boolean | `true` once `HybridInspectionPipeline` is loaded |
| `version` | string | API version |

---

#### `GET /categories`

Returns all trained PatchCore categories with their availability status and optimized threshold.

**Response:**
```json
{
  "total": 15,
  "categories": {
    "bottle": { "trained": true, "threshold": 0.3213 },
    "cable":  { "trained": true, "threshold": 0.4937 },
    "...": "..."
  }
}
```

---

### Inspection Endpoints

#### `POST /inspect`

Run the full hybrid inspection pipeline (PatchCore + YOLO11) on an uploaded image.

**Query Parameters:**

| Parameter | Type | Required | Description |
|---|---|---|---|
| `category` | string | ✅ Yes | Product category (must match a trained model) |

**Form Data:**

| Parameter | Type | Required | Description |
|---|---|---|---|
| `file` | file | ✅ Yes | Image file to inspect |

**Supported File Types:** `.jpg`, `.jpeg`, `.png`, `.bmp`, `.tiff`, `.tif`, `.webp`

**Maximum File Size:** 32 MB

**Supported Categories:**

| Category | Description |
|---|---|
| `bottle` | Glass bottles (broken large, broken small, contamination) |
| `cable` | Industrial cables (bent wire, cable swap, missing wire, poke insulation) |
| `capsule` | Pharmaceutical capsules (crack, faulty imprint, poke, scratch, squeeze) |
| `carpet` | Carpet tiles (color, cut, hole, metal contamination, thread) |
| `grid` | Metal grids (bent, broken, glue, metal contamination, thread) |
| `hazelnut` | Hazelnuts (crack, cut, hole, print) |
| `leather` | Leather panels (color, cut, fold, glue, poke) |
| `metal_nut` | Metal nuts (bent, color, flip, scratch) |
| `pill` | Pills (color, contamination, crack, faulty imprint, scratch, type) |
| `screw` | Screws (manipulated front, scratch head, scratch neck, thread side, thread top) |
| `tile` | Ceramic tiles (crack, glue, gray stroke, oil, rough) |
| `toothbrush` | Toothbrushes (defective bristles) |
| `transistor` | Transistors (bent lead, cut lead, damaged case, misplaced) |
| `wood` | Wood panels (color, combined, hole, liquid, scratch) |
| `zipper` | Zippers (broken teeth, fabric border, fabric interior, rough, split teeth, squeezed teeth) |

**Successful Response (200 OK):**

```json
{
  "filename": "bottle_sample.png",
  "category": "bottle",
  "status": "FAIL",
  "defect_type": "broken_large",
  "confidence": 0.8723,
  "anomaly_score": 87.23,
  "raw_anomaly_score": 0.7841,
  "threshold": 0.3213,
  "processing_time_s": 0.412,
  "yolo_detections": [
    {
      "class": "broken_large",
      "class_full": "bottle__broken_large",
      "confidence": 0.8723,
      "bbox": [124.5, 87.3, 298.1, 312.4],
      "bbox_area": 40892.1
    }
  ],
  "report_path": "backend/results/inspections/report_abc123.md",
  "heatmap_base64": "<base64-encoded PNG>"
}
```

**PASS Response:**

```json
{
  "filename": "bottle_good.png",
  "category": "bottle",
  "status": "PASS",
  "defect_type": "None",
  "confidence": 1.0,
  "anomaly_score": 12.5,
  "raw_anomaly_score": 0.2891,
  "threshold": 0.3213,
  "processing_time_s": 0.187,
  "yolo_detections": [],
  "report_path": "backend/results/inspections/report_def456.md",
  "heatmap_base64": "<base64-encoded PNG>"
}
```

---

**Response Field Reference:**

| Field | Type | Description |
|---|---|---|
| `filename` | string | Original uploaded filename (for display only) |
| `category` | string | Product category used for this inspection |
| `status` | string | `"PASS"` or `"FAIL"` — primary inspection verdict |
| `defect_type` | string | Detected defect class (YOLO prediction) or `"None"` |
| `confidence` | float | YOLO detection confidence (0–1), or 1.0 for PASS |
| `anomaly_score` | float | Normalized anomaly score (0–100); higher = more anomalous |
| `raw_anomaly_score` | float | Raw PatchCore score before normalization |
| `threshold` | float | Category-specific F1-optimized decision threshold |
| `processing_time_s` | float | Total wall-clock time from file save to response build |
| `yolo_detections` | array | List of all YOLO detections matching the category (empty on PASS) |
| `report_path` | string | Path to the generated Markdown inspection report on disk |
| `heatmap_base64` | string | Base64-encoded PNG of the anomaly heatmap overlay |

---

### YOLO Endpoints

#### `GET /yolo/models`

List available YOLO model weight files and whether they exist on disk.

**Response:**
```json
{
  "pretrained": {
    "key": "pretrained",
    "path": "/path/to/yolo11n.pt",
    "exists": true
  },
  "finetuned": {
    "key": "finetuned",
    "path": "/path/to/best_masks_v1.pt",
    "exists": true
  }
}
```

---

#### `POST /yolo/inspect`

Run YOLO-only defect detection (without PatchCore).

**Query Parameters:**

| Parameter | Type | Default | Description |
|---|---|---|---|
| `category` | string | required | Product category |
| `model` | string | `"pretrained"` | `"pretrained"` or `"finetuned"` |

**Form Data:** `file` (image)

---

## HTTP Status Codes

| Code | Meaning | When it Occurs |
|---|---|---|
| `200 OK` | Success | Inspection completed (PASS or FAIL) |
| `400 Bad Request` | Missing parameter | `category` is null (Phase 3 pending) |
| `413 Request Entity Too Large` | File too large | Upload exceeds 32 MB |
| `415 Unsupported Media Type` | Wrong file type | Extension not in allowed list |
| `422 Unprocessable Entity` | Unknown category | Category has no trained model |
| `500 Internal Server Error` | Server error | PatchCore or YOLO execution failed |

---

## Error Response Format

All errors return a JSON body:

```json
{
  "detail": "Unknown category 'widget'. Available categories: ['bottle', 'cable', ...]"
}
```

For unexpected server errors:
```json
{
  "error": "<exception message>",
  "category": "bottle",
  "filename": "image.png"
}
```

---

## Swagger UI Usage

1. Navigate to `http://localhost:8000/docs`
2. Click on the `POST /inspect` endpoint to expand it.
3. Click **"Try it out"**.
4. Enter the category in the `category` field (e.g., `bottle`).
5. Click **"Choose File"** and select your image.
6. Click **"Execute"**.
7. The response body will appear below with the full JSON result.
8. The `heatmap_base64` field can be decoded and rendered as a PNG image.

---

## Example cURL Requests

**Health check:**
```bash
curl http://localhost:8000/health
```

**List categories:**
```bash
curl http://localhost:8000/categories
```

**Inspect an image:**
```bash
curl -X POST "http://localhost:8000/inspect?category=leather" \
     -F "file=@datasets/leather/test/cut/000.png"
```

**Python requests example:**
```python
import requests

with open("test_image.png", "rb") as f:
    response = requests.post(
        "http://localhost:8000/inspect",
        params={"category": "bottle"},
        files={"file": ("test_image.png", f, "image/png")}
    )

result = response.json()
print(f"Status: {result['status']}")
print(f"Defect: {result['defect_type']}")
print(f"Score:  {result['anomaly_score']:.1f}/100")
```
