# Phase 5.4 — Fair Benchmark Protocol

**Date:** 2026-11-25  
**Target Hardware:** NVIDIA GeForce RTX 2050 (4 GB VRAM) + host CPU  
**Status:** Evaluation design only — **no training or benchmark runs executed.**

---

## 1. Model Arms Under Comparison

All candidate systems must be trained and calibrated strictly on identical **source-grouped CSDEI v1** `train` and `val` partitions and evaluated once on the frozen `test` and `external/unknown` cohorts:

1. **Arm 1 — YOLO11s Supervised Baseline:** Re-trained under leakage-free CSDEI v1 `train`/`val` (and separately logged alongside frozen historical V2 `runs/detect/runs/mvtec/yolo11s_mvtec73_v2-6/weights/best.pt` strictly on non-overlapping provenance).
2. **Arm 2 — PatchCore Unsupervised Anomaly Baseline:** Memory banks fitted strictly on normal-only `train/good` specimens; thresholds and score scalers fitted strictly on `val` (Option A normal-quantile AND Option B stratified `val`, frozen prior to `test`).
3. **Arm 3 — Current Gated Hybrid (`PatchCore → YOLO`):** Evaluates the sequential PASS-short-circuit gate (and explicitly measures known-defect suppression when PatchCore scores `< threshold` on defective images).
4. **Arm 4 — Proposed Advanced Hybrid Architecture (Future CSDEI Experiment):** Parallel/calibrated score fusion + abstention/review routing (`PASS` / `FAIL` / `REVIEW_ABSTAIN`) capable of unknown-defect flagging and tiny-defect ROI/tiling rescue.

---

## 2. Metric Compatibility & Reporting Tracks

> **Strict Rule:** Never directly compare object-detection bounding-box **mAP** against image-level anomaly **AUROC**. Each metric is reported only across models that share the same output contract and ground-truth surface.

### Track 1 — Common Image-Level Inspection Decision (`PASS` vs `FAIL` vs `REVIEW`)
*Applies to ALL 4 Arms (YOLO via `max_box_conf >= tau_yolo`; PatchCore via `score >= tau_pc`; Hybrid/CSDEI via calibrated fusion rule).*
- **Image-Level Binary Discrimination (Threshold-Free):** Image-level **AUROC**, **AUPRC** (average precision on anomaly detection).
- **Frozen-Threshold Operating Metrics:**
  - **Accuracy**, **Precision**, **Recall**, **F1**
  - **False Acceptance Rate (FAR / Miss Rate of Defects):** $\text{FAR} = \frac{\text{FN}}{\text{TP} + \text{FN}}$ (defective parts wrongly passed as `PASS` — highest industrial safety risk).
  - **False Rejection Rate (FRR / False Alarm Rate on Good Parts):** $\text{FRR} = \frac{\text{FP}}{\text{TN} + \text{FP}}$ (good parts wrongly rejected as `FAIL`).
- **Confidence Calibration:** Expected Calibration Error (**ECE**, 10–15 bins), **Brier Score**, and reliability curves on `test` using calibration frozen on `val`.
- **Unknown-Defect / Abstention Handling (for Arms 2, 3, 4 on held-out unseen defect classes):**
  - Unknown-defect detection rate (fraction of novel-class specimens flagged `FAIL` or `REVIEW_ABSTAIN` rather than `PASS`), and Selective Risk–Coverage curve (FAR/FRR vs abstention rate).

### Track 2 — Defect Localization & Classification (Known-Defect Classes)
*Applies to Arms 1, 3, 4 (bounding-box output).*
- **Detection Metrics:** **Precision**, **Recall**, **F1**, **mAP@50**, **mAP@50-95**, **Per-class AP@50** (highlighting the 5–10 rare/small classes such as `screw__manipulated_front`, `cable__cable_swap`, `cable__combined`, `zipper__combined`, `pill__combined`), **73-class Confusion Matrix** (and category-scoped confusion matrix), and **Mean Box IoU** on matched TP detections.
- *Critical Diagnostic for Arm 3:* Report **Hybrid Defect-Suppression Delta** ($\Delta \text{Recall}_{\text{known}} = \text{Recall}_{\text{Hybrid}} - \text{Recall}_{\text{YOLO}}$) to prove whether PatchCore gating hides known defects that YOLO would otherwise detect.

### Track 3 — Pixel-Level Anomaly Localization
*Applies to Arms 2, 3, 4 (continuous anomaly map vs MVTec pixel `ground_truth` masks).*
- **Pixel-level AUROC** and **AUPRO** (Area Under Per-Region Overlap up to 0.30 FPR — standard for small-defect localization sensitivity where pixel-AUROC saturates due to background dominance).

### Track 4 — System & Resource Efficiency (RTX 2050 4 GB VRAM & CPU)
*Measured identically across all 4 Arms with fixed warmup (10 images) and timed pass (≥100 images, batch=1 streaming industrial inspection):*
- **GPU Inference Latency:** median (p50) and p95 ms/image, plus **FPS** ($1000 / \text{mean ms}$).
- **CPU Inference Latency:** median (p50) and p95 ms/image, plus **FPS**.
- **Peak VRAM:** `torch.cuda.max_memory_allocated()` in MB (must remain safely within 4,096 MB RTX 2050 budget).
- **Model Footprint:** total serialized artifact size on disk (MB) and parameter count.

---

## 3. Statistical Rigor
- Report **95% bootstrap confidence intervals** (1,000 specimen-level resamples) for image-level AUROC, F1, FAR, FRR, and mAP@50.
- Run paired **McNemar's test** on `PASS`/`FAIL` errors between Arm 3 and Arm 4 on the frozen test partition.
