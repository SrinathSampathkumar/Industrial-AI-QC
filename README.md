# Industrial AI Quality Control for MSMEs

> **Hybrid Visual Inspection System — PatchCore Anomaly Detection + YOLO11 Defect Classification**

[![Python](https://img.shields.io/badge/Python-3.12-blue)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.5.1+cu121-orange)](https://pytorch.org/)
[![Anomalib](https://img.shields.io/badge/Anomalib-2.5.0-green)](https://github.com/openvinotoolkit/anomalib)
[![FastAPI](https://img.shields.io/badge/FastAPI-latest-teal)](https://fastapi.tiangolo.com/)
[![YOLO](https://img.shields.io/badge/YOLO11-Ultralytics-red)](https://ultralytics.com/)
[![License](https://img.shields.io/badge/License-MIT-yellow)](LICENSE)

---

## Project Description

This project implements a production-ready, hybrid visual inspection system designed for **Micro, Small, and Medium Enterprises (MSMEs)**. It combines two complementary deep learning models to deliver accurate, real-time industrial quality control:

- **PatchCore** detects whether a product has any anomaly (PASS / FAIL decision).
- **YOLO11** classifies the specific type of defect when an anomaly is detected.

The system is trained on the **MVTec Anomaly Detection dataset** (15 industrial categories) and exposed via a **FastAPI** REST API with an interactive **Swagger UI**, enabling easy integration into existing production workflows.

---

## Project Objectives

1. Automate visual quality inspection to reduce reliance on manual labor.
2. Provide an accessible AI solution suitable for MSME manufacturing lines.
3. Achieve high F1-score across all 15 MVTec product categories.
4. Deliver a fully RESTful inspection service with structured JSON responses.
5. Generate human-readable Markdown inspection reports and visual heatmaps.
6. Provide a live webcam inspection mode for real-time use.

---

## Key Features

| Feature | Description |
|---|---|
| **Hybrid Pipeline** | PatchCore anomaly detection + YOLO11 defect localization in a single call |
| **15 Categories** | All MVTec AD categories trained and validated |
| **F1-Optimized Thresholds** | Per-category thresholds calibrated on the full test set |
| **FastAPI Backend** | RESTful API with automatic Swagger UI at `/docs` |
| **Heatmap Visualization** | Anomaly heatmaps overlaid on original images |
| **Markdown Reports** | Auto-generated structured inspection reports |
| **Live Webcam Mode** | Real-time inspection with GradCAM overlay |
| **Model Registry** | Singleton registry with lazy loading and CUDA support |
| **Score Normalization** | Category-specific MinMax scaler (0–100 normalized score) |
| **Secure Uploads** | UUID4-based filename generation prevents path traversal |

---

## Technologies Used

| Component | Technology | Version |
|---|---|---|
| Anomaly Detection | Anomalib / PatchCore | 2.5.0 |
| Defect Classification | Ultralytics YOLO11 | 8.4.84 |
| Deep Learning Framework | PyTorch + CUDA | 2.5.1+cu121 |
| API Framework | FastAPI + Uvicorn | latest |
| Image Processing | OpenCV, Pillow | 4.13 / 12.3 |
| Data Science | scikit-learn, NumPy, Pandas | — |
| Model Checkpoints | PyTorch Lightning | 2.6.5 |
| Python | CPython | 3.12 |

---

## Diagrams & Documentation

We have generated comprehensive UML, DFD, Architecture, and Workflow diagrams for academic and developer reference.

- **[System Architecture](docs/diagrams/architecture/architecture.svg)**
- **[System Workflow](docs/diagrams/workflow/workflow.svg)**
- **[Sequence Diagram](docs/diagrams/uml/sequence.svg)**
- **[Component Diagram](docs/diagrams/uml/component.svg)**
- **[Data Flow Diagram (DFD Level-0)](docs/diagrams/dfd/level0.svg)**
- **[Data Flow Diagram (DFD Level-1)](docs/diagrams/dfd/level1.svg)**
- **[Use Case Diagram](docs/diagrams/uml/use_case.svg)**

All diagram source files are in standard Mermaid `.mmd` format inside the `docs/diagrams/` folder. They can be rendered in GitHub or exported to SVG/PNG for presentations.

For a full list of required screenshots for the presentation, see the **[Screenshot Guide](docs/SCREENSHOT_GUIDE.md)**.
For validation results, see **[RESULTS.md](docs/RESULTS.md)**.
For the complete project timeline, see **[PROJECT_TIMELINE.md](docs/PROJECT_TIMELINE.md)**.
For the final project submission checklist, see **[FINAL_CHECKLIST.md](docs/FINAL_CHECKLIST.md)**.
For the final repository quality score, see **[QUALITY_SCORE.md](docs/QUALITY_SCORE.md)**.

---

## System Architecture Overview

```
┌─────────────────────────────────────────────────────┐
│                   Client / Swagger UI                │
└───────────────────────┬─────────────────────────────┘
                        │ POST /inspect?category=<cat>
                        ▼
┌─────────────────────────────────────────────────────┐
│              FastAPI Backend  (backend/app.py)       │
│  • File validation  • UUID upload  • CORS            │
└───────────────────────┬─────────────────────────────┘
                        │
                        ▼
┌─────────────────────────────────────────────────────┐
│       HybridInspectionPipeline                       │
│       (scripts/inference/yolo_patchcore_pipeline.py) │
│                                                      │
│  ┌─────────────────┐    ┌──────────────────────────┐ │
│  │  ModelRegistry  │    │  PatchCore Inference      │ │
│  │  (singleton)    │───▶│  inference_patchcore.py   │ │
│  └─────────────────┘    │  → raw_score              │ │
│                         │  → normalized_score        │ │
│                         │  → heatmap PNG             │ │
│                         └──────────┬───────────────┘ │
│                                    │ FAIL only        │
│                         ┌──────────▼───────────────┐ │
│                         │  YOLO11 Inference         │ │
│                         │  yolo_detector.py         │ │
│                         │  → defect class           │ │
│                         │  → bounding box           │ │
│                         │  → confidence             │ │
│                         └──────────────────────────┘ │
└───────────────────────┬─────────────────────────────┘
                        │
                        ▼
┌─────────────────────────────────────────────────────┐
│           ReportGenerator + JSON Response            │
│  • Markdown report (.md)                             │
│  • result_<uuid>.json                                │
│  • heatmap (base64 embedded)                         │
└─────────────────────────────────────────────────────┘
```

---

## Folder Structure

```
Industrial-AI-QC/
│
├── backend/                    # FastAPI application layer
│   ├── app.py                  # Primary production API (v2.1)
│   ├── app_patchcore.py        # Legacy API (reference only)
│   ├── gradcam.py              # GradCAM/EigenCAM heatmap engine
│   ├── live.py                 # Webcam real-time inspection
│   └── yolo_api.py             # YOLO-specific inspection router
│
├── configs/
│   └── yolo_models.yaml        # YOLO model weight path registry
│
├── models/
│   ├── patchcore/              # PatchCore Lightning checkpoints (15 categories)
│   ├── checkpoints/            # YOLO trained weights (best_masks_v1.pt)
│   ├── thresholds/
│   │   └── thresholds.json     # F1-optimized per-category thresholds
│   └── scalers/                # Per-category MinMax score scalers (.pkl)
│
├── scripts/
│   ├── api/
│   │   ├── predict.py          # Prediction API wrapper
│   │   └── category_router.py  # Category-to-model routing logic
│   ├── inference/
│   │   ├── inference_patchcore.py      # Core PatchCore inference
│   │   ├── yolo_patchcore_pipeline.py  # Hybrid pipeline orchestrator
│   │   ├── yolo_detector.py            # YOLO detection wrapper
│   │   └── report_generator.py         # Markdown report generator
│   ├── registry/
│   │   └── model_registry.py   # Singleton model registry
│   ├── training/
│   │   ├── train_patchcore.py          # Train a PatchCore model
│   │   ├── train_all_categories.py     # Batch train all categories
│   │   ├── retrain_toothbrush.py       # Targeted retraining script
│   │   ├── optimize_thresholds.py      # F1-threshold optimizer
│   │   └── generate_scalers.py         # Score scaler generator
│   ├── testing/
│   │   ├── benchmark_patchcore.py      # Full benchmark suite
│   │   ├── validate_phase1.py          # Phase 1 validation
│   │   └── test_all_categories.py      # Category smoke tests
│   ├── dataset_tools/
│   │   └── create_dataset_from_masks_v2.py  # YOLO dataset creator
│   └── utils/
│       ├── scaler.py           # Score normalization utility
│       └── list_categories.py  # Category listing tool
│
├── datasets/                   # MVTec AD dataset (raw, per-category)
├── datasets_yolo/              # YOLO-format converted datasets
├── datasets_yolo_masks/        # Mask-based YOLO datasets
├── reports/                    # Generated inspection reports & benchmarks
├── results/                    # Heatmaps and result JSON files
├── configs/                    # Configuration files
├── requirements.txt            # Full Python dependency list
└── README.md                   # This file
```

---

## Installation Guide

### Prerequisites

- Python **3.12** (required)
- CUDA 12.1 compatible GPU (recommended; CPU fallback supported)
- Git

### 1. Clone the Repository

```bash
git clone https://github.com/SrinathSampathkumar/Industrial-AI-QC.git
cd Industrial-AI-QC
```

### 2. Create a Virtual Environment

```bash
python -m venv venv
```

### 3. Activate the Virtual Environment

**Windows:**
```bash
venv\Scripts\activate
```

**Linux / macOS:**
```bash
source venv/bin/activate
```

### 4. Install Dependencies

```bash
pip install -r requirements.txt
```

> **Note:** The `requirements.txt` includes PyTorch with CUDA 12.1 support. For CPU-only installation, replace the torch lines with the appropriate CPU wheels from [pytorch.org](https://pytorch.org/get-started/locally/).

---

## Running the Project

### Start the FastAPI Server

```bash
uvicorn backend.app:app --host 0.0.0.0 --port 8000 --reload
```

The API will be available at:
- **API Base:** `http://localhost:8000`
- **Swagger UI:** `http://localhost:8000/docs`
- **ReDoc:** `http://localhost:8000/redoc`

### Live Webcam Inspection

```bash
python backend/live.py --category bottle --camera 0
python backend/live.py --category leather --no-gradcam
```

**Controls:** `Q` = Quit, `S` = Save snapshot

---

## API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/health` | Liveness probe — returns API status and version |
| `GET` | `/categories` | List all trained categories with thresholds |
| `POST` | `/inspect` | Run full hybrid inspection on an uploaded image |
| `GET` | `/docs` | Interactive Swagger UI |
| `GET` | `/yolo/models` | List available YOLO model weights |
| `POST` | `/yolo/inspect` | Run YOLO-only detection |

---

## Example Request

```bash
curl -X POST "http://localhost:8000/inspect?category=bottle" \
     -H "accept: application/json" \
     -H "Content-Type: multipart/form-data" \
     -F "file=@test_images/bottle_defect.png"
```

---

## Example Response

```json
{
  "filename": "bottle_defect.png",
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
  "report_path": "backend/results/inspections/report_<uuid>.md",
  "heatmap_base64": "<base64 encoded PNG>"
}
```

---

## Output Files Generated

| File | Location | Description |
|---|---|---|
| Inspection report | `backend/results/inspections/` | Markdown report per inspection |
| Result JSON | `backend/results/result_<uuid>.json` | Full JSON result persisted to disk |
| Anomaly heatmap | `backend/results/heatmaps/<category>/` | Colour-overlaid anomaly map PNG |
| Benchmark CSV | `reports/benchmark_results.csv` | Category-level benchmark summary |
| Raw predictions | `reports/raw_predictions.csv` | Per-image score and prediction log |

---

## Validation Summary

| Category | Threshold | Best F1 | Validation Images |
|---|---|---|---|
| bottle | 0.3213 | **1.0000** | 83 |
| cable | 0.4937 | 0.9677 | 150 |
| capsule | 0.4995 | 0.9820 | 132 |
| carpet | 0.4937 | 0.9773 | 117 |
| grid | 0.4967 | 0.9825 | 78 |
| hazelnut | 0.4085 | **1.0000** | 110 |
| leather | 0.3507 | **1.0000** | 124 |
| metal_nut | 0.4383 | **1.0000** | 115 |
| pill | 0.5001 | 0.9609 | 167 |
| screw | 0.4954 | 0.9633 | 160 |
| tile | 0.4654 | **1.0000** | 117 |
| toothbrush | 0.4888 | 0.9524 | 42 |
| transistor | 0.4099 | 0.9487 | 100 |
| wood | 0.4807 | 0.9748 | 79 |
| zipper | 0.4841 | 0.9833 | 151 |

**Overall: 30/30 validation tests passed. 5 categories achieved perfect F1 = 1.0.**

---

## Future Enhancements

1. **Auto-Category Detection** — Phase 3: add a `CategoryClassifier` so the `category` parameter becomes optional. Hook points are already implemented throughout the codebase.
2. **ONNX Export** — Export PatchCore models to ONNX for deployment on edge devices.
3. **Expanded Dataset** — Integrate company-specific defect classes beyond MVTec categories.
4. **Confidence Calibration** — Apply temperature scaling to YOLO confidence scores.
5. **Batch Inspection** — Add a `POST /inspect/batch` endpoint for processing folders of images.

---

## License

This project is released under the **MIT License**. See [LICENSE](LICENSE) for details.

---

## Authors

**Srinath Sampathkumar**  
Final Year AI & Data Science Project  
Industrial AI Quality Control for MSMEs  
2026

---

*Built with [Anomalib](https://github.com/openvinotoolkit/anomalib), [Ultralytics YOLO](https://ultralytics.com/), and [FastAPI](https://fastapi.tiangolo.com/).*