# User Manual — Industrial AI Quality Control

> How to perform a product inspection using the web interface (Swagger UI).

---

## Overview

This manual guides an end user through the complete inspection workflow — from opening the interface to interpreting the result and accessing the generated report and heatmap.

No programming knowledge is required. All steps are performed through the browser.

---

## Prerequisites

Before starting, confirm:
- The API server is running (contact your system administrator if unsure).
- You have a browser open (Chrome or Firefox recommended).
- You have the image file you want to inspect saved on your computer.
- You know which product category the image belongs to (e.g., `bottle`, `cable`, `leather`).

---

## Step 1 — Open the Inspection Interface

Open your browser and navigate to:

```
http://localhost:8000/docs
```

*[Screenshot placeholder: Swagger UI home page showing the list of available endpoints]*

You will see the **Swagger UI** — an interactive API documentation page. The main endpoint you will use is `POST /inspect`.

---

## Step 2 — Check System Status (Optional)

Before running an inspection, you can verify the system is ready:

1. Click on `GET /health`.
2. Click **"Try it out"**.
3. Click **"Execute"**.
4. Confirm the response shows `"status": "healthy"` and `"pipeline_ready": true`.

*[Screenshot placeholder: /health response showing status: healthy]*

If the status is `"loading"`, wait a few seconds and try again. The system is still initializing.

---

## Step 3 — Check Available Categories (Optional)

To see which product categories are available:

1. Click on `GET /categories`.
2. Click **"Try it out"**.
3. Click **"Execute"**.

The response lists all trained categories with their thresholds.

*[Screenshot placeholder: /categories response showing bottle, cable, leather, etc.]*

---

## Step 4 — Open the Inspection Endpoint

1. Scroll down to the **Inspection** section.
2. Click on `POST /inspect`.
3. The endpoint expands to show its parameters.

*[Screenshot placeholder: POST /inspect endpoint expanded in Swagger UI]*

---

## Step 5 — Select Your Product Category

1. Click **"Try it out"** (top-right of the endpoint panel).
2. In the `category` field, type the product category for your image.

   **Available categories:**
   ```
   bottle    cable     capsule   carpet    grid
   hazelnut  leather   metal_nut pill      screw
   tile      toothbrush transistor wood    zipper
   ```

3. Enter exactly one category name in lowercase, with underscores if needed (e.g., `metal_nut`).

*[Screenshot placeholder: category field filled with "bottle"]*

---

## Step 6 — Upload Your Image

1. In the `file` section, click **"Choose File"**.
2. Navigate to the image you want to inspect.
3. Select the file and click **"Open"**.

**Accepted formats:** `.jpg`, `.jpeg`, `.png`, `.bmp`, `.tiff`, `.webp`

**Maximum size:** 32 MB

*[Screenshot placeholder: file upload dialog with an image selected]*

---

## Step 7 — Execute the Inspection

Click the blue **"Execute"** button.

The system will:
1. Upload and validate your image.
2. Run PatchCore anomaly detection.
3. If anomalous, run YOLO11 defect classification.
4. Generate an anomaly heatmap.
5. Generate a Markdown inspection report.
6. Return the complete result.

**Typical processing time:** 0.2 – 0.8 seconds (GPU), 1 – 5 seconds (CPU).

*[Screenshot placeholder: Execute button being clicked]*

---

## Step 8 — Interpret the Result

The response body appears below the Execute button.

*[Screenshot placeholder: Full JSON response in Swagger UI]*

### Understanding the Key Fields

#### `status`

```json
"status": "PASS"
```
or
```json
"status": "FAIL"
```

- **PASS** — The product is normal. No anomaly was detected. No defect classification was performed.
- **FAIL** — An anomaly was detected. The product should be flagged for rejection or re-inspection.

---

#### `defect_type`

```json
"defect_type": "broken_large"
```

The specific type of defect identified by YOLO11. Only present when status is `FAIL`.

If YOLO did not find a matching defect class, this field will be `"None"` — meaning PatchCore flagged the image but YOLO could not identify the specific defect type.

---

#### `anomaly_score`

```json
"anomaly_score": 87.23
```

A normalized score from **0 to 100**:
- **0–30:** Clearly normal product.
- **30–50:** Borderline — near the threshold.
- **50–100:** Clearly anomalous product.

---

#### `confidence`

```json
"confidence": 0.8723
```

YOLO's confidence that the detected defect class is correct (0 to 1). Higher is better.

---

#### `yolo_detections`

```json
"yolo_detections": [
  {
    "class": "broken_large",
    "confidence": 0.8723,
    "bbox": [124.5, 87.3, 298.1, 312.4],
    "bbox_area": 40892.1
  }
]
```

The bounding box coordinates `[x1, y1, x2, y2]` show where on the image the defect was located.

---

#### `processing_time_s`

```json
"processing_time_s": 0.412
```

Total time taken for the inspection in seconds.

---

## Step 9 — View the Heatmap

The `heatmap_base64` field contains the anomaly heatmap as a base64-encoded PNG.

To view the heatmap:
1. Copy the value of `heatmap_base64` from the response.
2. Open a browser tab and navigate to: `https://base64.guru/converter/decode/image`
3. Paste the base64 string and click **"Decode Base64 to Image"**.

*[Screenshot placeholder: Decoded heatmap showing red anomaly region on a bottle image]*

**Heatmap colour guide:**
- **Blue / Cool tones** → Normal regions
- **Yellow / Warm tones** → Mildly anomalous
- **Red / Hot tones** → Strongly anomalous regions

The heatmap is also saved to disk at the path shown in `report_path`.

---

## Step 10 — Read the Inspection Report

The `report_path` field shows where the Markdown report was saved on the server (e.g., `backend/results/inspections/report_abc123.md`).

The report contains:
- Timestamp and inspection metadata
- PASS / FAIL verdict
- Anomaly scores
- YOLO detection table
- Processing time

Open the file in any Markdown viewer or text editor.

---

## Decision Guide

| Result | `status` | `anomaly_score` | Recommended Action |
|---|---|---|---|
| Clearly normal | `PASS` | 0 – 30 | Release product |
| Borderline normal | `PASS` | 30 – 50 | Release, or manual re-check if strict |
| Anomaly detected, defect identified | `FAIL` | 50 – 100 | Reject / quarantine; defect type recorded |
| Anomaly detected, defect unidentified | `FAIL` | 50 – 100 | Reject / quarantine; manual inspection recommended |

---

## Frequently Asked Questions

**Q: What if I select the wrong category?**
The system will still process the image, but the result will be unreliable. PatchCore is category-specific — a `bottle` model will not produce meaningful results for a `cable` image.

**Q: What if my image is not in the allowed format?**
The API will return HTTP 415 (Unsupported Media Type). Convert the image to JPG or PNG before uploading.

**Q: Can I inspect multiple images at once?**
Currently, the API accepts one image per request. Submit multiple requests sequentially for batch inspection.

**Q: How accurate is the system?**
Overall best F1 score across 15 categories ranges from 0.9487 to 1.0000. See the Validation Summary in the README for per-category details.

**Q: Where are the heatmaps saved?**
On the server at `backend/results/heatmaps/<category>/`. Contact your system administrator to access these files.
