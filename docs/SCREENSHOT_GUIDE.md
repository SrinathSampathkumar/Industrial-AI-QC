# Project Screenshot Guide

> List of required screenshots to be captured for the final presentation, IEEE paper, and GitHub README.

Save all captured screenshots to: `docs/diagrams/images/`

---

## 1. Interface & Interaction

- [ ] **Swagger UI Home:** Show the `/docs` page with `/health`, `/categories`, and `/inspect` endpoints visible.
- [ ] **Category List Output:** Screenshot of the JSON response from `GET /categories` showing available models and thresholds.
- [ ] **Image Upload Dialog:** Show the Swagger UI `/inspect` endpoint expanded, with a category entered and an image file selected.

## 2. System Outputs

- [ ] **Good Prediction (PASS):** Swagger UI JSON response showing `"status": "PASS"` and an empty `yolo_detections` array.
- [ ] **Defect Prediction (FAIL):** Swagger UI JSON response showing `"status": "FAIL"`, a specific `defect_type` (e.g., `bottle__broken_large`), and bounding box coordinates.
- [ ] **Anomaly Heatmap:** Side-by-side comparison of an original anomalous image and its generated JET-colormap heatmap overlay.
- [ ] **Markdown Report:** Rendered view of the generated `report_<uuid>.md` file showing the verdict, score tables, and YOLO detections.

## 3. Code & Architecture

- [ ] **Folder Structure:** IDE (e.g., VS Code) file explorer view showing the clean organization of `backend/`, `scripts/`, `models/`, and `docs/`.
- [ ] **Live Webcam Mode:** Screenshot of the OpenCV window from `live.py` showing real-time inference with HUD (score, verdict, and GradCAM overlay).
- [ ] **Terminal Logs:** Command prompt window showing successful `uvicorn` startup and clean INFO-level logging during an inspection request.
