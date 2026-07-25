# Project Timeline

> Chronological roadmap of project phases and major milestones.

---

## Phase 1: Foundation & Anomaly Detection
**Objective:** Establish the repository and implement robust binary PASS/FAIL defect detection.

- **Project Start & Initialization:** Repository setup, virtual environment configuration, and dataset organization (MVTec AD).
- **PatchCore Integration:** Implementation of the Anomalib PatchCore model for unsupervised anomaly detection.
- **Multi-Category Training:** Automated training scripts developed. All 15 MVTec categories trained and serialized as PyTorch Lightning checkpoints.
- **Phase 1 Validation:** Initial testing confirmed successful anomaly detection but highlighted the need for mathematically derived thresholds.

---

## Phase 2: Classification & Hybrid Integration
**Objective:** Add specific defect classification and integrate both models into a single efficient pipeline.

- **YOLO11 Integration:** Mask-based annotations converted to bounding boxes. 73-class YOLO11 model trained to classify specific defect types (e.g., `bottle__broken_large`).
- **Hybrid Pipeline Orchestration:** `HybridInspectionPipeline` developed. Implemented "Fail Fast" logic: PatchCore runs first; YOLO only executes if PatchCore flags an anomaly.
- **Threshold Optimization:** F1-sweep algorithm implemented. Per-category optimal thresholds computed and stored in `thresholds.json`.

---

## Phase 3: API & Visualization
**Objective:** Expose the models via a production-ready REST API and generate human-readable outputs.

- **FastAPI Development:** Primary `app.py` built. Endpoints for `/health`, `/categories`, and `/inspect` implemented.
- **Model Registry:** Singleton `ModelRegistry` created for memory-efficient, lazy-loaded caching of 15 PatchCore models.
- **Heatmap Generation:** JET-colormap anomaly overlay integrated directly into the inference loop.
- **Markdown Reports:** `ReportGenerator` added to automatically construct structured inspection reports for every API call.
- **Live Webcam Mode:** Real-time inference script (`live.py`) with EigenCAM hook built for live factory floor demonstration.

---

## Phase 4: Production Polish & Final Validation
**Objective:** Clean the codebase, secure the API, and finalize academic documentation.

- **Codebase Cleanup:** Removed duplicate discovery logic, dead exceptions, and debug logs. Replaced f-strings with lazy logging. 
- **Security & Stability:** Fixed path traversal vulnerabilities (UUID4 uploads). Resolved CUDA device mismatch errors for GPU deployment. Promoted scalers to singletons.
- **Final Validation:** 30/30 hold-out test images passed successfully. 15 categories achieved F1 > 0.94.
- **Documentation Complete:** README, API Docs, Developer Guide, User Manual, and System Workflow diagrams generated. Codebase frozen for final submission.
