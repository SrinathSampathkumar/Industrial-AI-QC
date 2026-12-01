# Phase 5.1 — PatchCore Leakage Remediation Plan

**Date:** 2026-11-25  
**Basis:** [audit_20261125T112608Z](file:///c:/PROJECTS/Industrial-AI-QC/experiments/csdei_v1/phase4/audit_20261125T112608Z/phase4_summary.md), [patchcore_leakage_audit.json](file:///c:/PROJECTS/Industrial-AI-QC/experiments/csdei_v1/phase4/audit_20261125T112608Z/patchcore_leakage_audit.json)  
**Status:** Design only — **no models retrained, no thresholds or scalers refitted, legacy results preserved.**

---

## 1. Forensic Investigation of Existing PatchCore Pipeline

We audited all seven PatchCore training, calibration, benchmarking, and inference artifacts:
- [train_patchcore.py](file:///c:/PROJECTS/Industrial-AI-QC/scripts/training/train_patchcore.py)
- [generate_raw_predictions.py](file:///c:/PROJECTS/Industrial-AI-QC/scripts/testing/generate_raw_predictions.py)
- [optimize_thresholds.py](file:///c:/PROJECTS/Industrial-AI-QC/scripts/training/optimize_thresholds.py)
- [generate_scalers.py](file:///c:/PROJECTS/Industrial-AI-QC/scripts/training/generate_scalers.py)
- [benchmark_patchcore.py](file:///c:/PROJECTS/Industrial-AI-QC/scripts/testing/benchmark_patchcore.py) *(note: `scripts/evaluation/benchmark_patchcore.py` does not exist; the active script lives under `scripts/testing/`)*
- [raw_predictions.csv](file:///c:/PROJECTS/Industrial-AI-QC/reports/raw_predictions.csv) (`1,725` rows)
- [benchmark_results.csv](file:///c:/PROJECTS/Industrial-AI-QC/reports/benchmark_results.csv) (`15` rows)
- [thresholds.json](file:///c:/PROJECTS/Industrial-AI-QC/models/thresholds/thresholds.json) and `models/scalers/*_scaler.pkl`

### Answers to the Seven Required Diagnostic Questions

1. **Where does leakage occur?**  
   Leakage occurs in the **post-training calibration & evaluation loop** across **all 15 MVTec AD categories**:
   - `generate_raw_predictions.py` evaluates `models/patchcore/<cat>` on `datasets/<cat>/test/**` (`1,725` images) and writes `reports/raw_predictions.csv`.
   - `optimize_thresholds.py` reads `reports/raw_predictions.csv`, sweeps 200 thresholds across `[scores.min(), scores.max()]`, maximizes `f1_score` against `true_label` (MVTec test ground-truth labels), and persists `models/thresholds/thresholds.json`.
   - `generate_scalers.py` reads the exact same `reports/raw_predictions.csv` and fits `MinMaxScaler(feature_range=(0, 100))` on all test scores per category, saving `models/scalers/<cat>_scaler.pkl`.
   - `benchmark_patchcore.py` evaluates `reports/raw_predictions.csv` using `models/thresholds/thresholds.json` and writes `reports/benchmark_results.csv` (`15/15` categories match `datasets/<cat>/test` counts, score min/max, and recomputed F1-optimal thresholds).

2. **Which metrics are affected?**
   - **Directly leaked (invalid as unbiased test metrics):** `threshold_used`, `accuracy`, `precision`, `recall`, `f1`, and `normalized_score_range` in `reports/benchmark_results.csv` and `best_f1` in `models/thresholds/thresholds.json`.
   - **Unaffected by threshold/scaler fitting (but single-benchmark limited):** `auroc` (image-level AUROC is rank-based and threshold-invariant) and `pixel_AUROC` (recorded in `models/patchcore/<cat>/metrics.json`), though still measured on only one public test partition.
   - **Indirectly invalidated in hybrid mode:** `HybridInspectionPipeline` ([yolo_patchcore_pipeline.py](file:///c:/PROJECTS/Industrial-AI-QC/scripts/inference/yolo_patchcore_pipeline.py)) gates YOLO using `pc_result["prediction"] == "Normal"` from `thresholds.json`, so hybrid PASS/FAIL rates inherit the test-tuned operating point.

3. **Were existing feature embeddings influenced by test data?**  
   **No.** In [train_patchcore.py](file:///c:/PROJECTS/Industrial-AI-QC/scripts/training/train_patchcore.py) (`lines 253-275`), PatchCore uses `backbone="wide_resnet50_2"` (pretrained ImageNet weights, frozen — no gradient updates) and extracts features from `layers=["layer2", "layer3"]`.

4. **Did PatchCore memory banks use only normal training images?**  
   **Yes (Confirmed via code and metadata).** `MVTecAD` datamodule `datamodule.train_data` loads only `datasets/<cat>/train/good`, and `models/patchcore/<cat>/metadata.json` records `training_images` matching the exact `train/good` counts (`bottle=209`, `cable=224`, ..., `zipper=240`, total `3,629` normal images).  
   *Caveat during `train_patchcore.py`:* Anomalib's `MVTecAD` default splits `val_data` from `test_data` (`val_split_mode="from_test"`), which affects `engine.test()` normalization/threshold metadata (`metrics.json`), though `models/patchcore/<cat>/threshold.json` recorded `"image_threshold": "fitted_at_inference"` rather than a numeric threshold, and `generate_raw_predictions.py` / `inference_patchcore.py` set `model.pre_processor = None` before calling `model(image_tensor)`.

5. **Did threshold optimization use test labels?**  
   **Yes (15/15 categories).** Verified by source AST and exact numerical reproduction in [patchcore_leakage_audit.json](file:///c:/PROJECTS/Industrial-AI-QC/experiments/csdei_v1/phase4/audit_20261125T112608Z/patchcore_leakage_audit.json) (`15/15` match `datasets/<cat>/test` counts and 200-step F1 maximization).

6. **Did scaler fitting use test predictions?**  
   **Yes (15/15 categories).** `generate_scalers.py` fits `MinMaxScaler` on `df[df["category"] == category]["score"]` from `reports/raw_predictions.csv` (`test` scores).

7. **Can the reported results be reproduced — and are there hidden drifts?**  
   - **Snapshot reproducibility:** Yes — evaluating `models/thresholds/thresholds.json` on `reports/raw_predictions.csv` reproduces `reports/benchmark_results.csv` to 4 decimal places across all 15 categories.
   - **Critical checkpoint-vs-report drift discovered:** `retrain_toothbrush.py` backed up the `k=5` model to `models/patchcore/toothbrush_backup_k5` (`image_AUROC = 0.9194`) and overwrote `models/patchcore/toothbrush` with a `k=9` retrain (`image_AUROC = 0.9167` in `metrics.json`). However, `reports/raw_predictions.csv`, `reports/benchmark_results.csv`, `models/thresholds/thresholds.json`, and `models/scalers/toothbrush_scaler.pkl` **still correspond to the old `k=5` snapshot (`0.9194`)**, while `ModelRegistry` loads the `k=9` checkpoint!
   - **Preprocessing mismatch risk:** `inference_patchcore.py` and `generate_raw_predictions.py` set `model.pre_processor = None` and hardcode `Resize((256, 256), antialias=True)` with ImageNet normalization, instead of using Anomalib's saved model transform/datamodule preprocessing.

---

## 2. Labelling Existing Artifacts as Legacy

All existing PatchCore benchmark outputs MUST remain untouched on disk and be cited strictly under the label **`LEGACY_TEST_TUNED_RESULTS`**:
- `reports/raw_predictions.csv` → `LEGACY_TEST_TUNED_RESULTS` (pre-retrain snapshot for `toothbrush`)
- `reports/raw_predictions_week2.csv` → `LEGACY_TEST_TUNED_RESULTS`
- `reports/benchmark_results.csv` → `LEGACY_TEST_TUNED_RESULTS`
- `models/thresholds/thresholds.json` → `LEGACY_TEST_TUNED_THRESHOLDS`
- `models/scalers/*_scaler.pkl` → `LEGACY_TEST_TUNED_SCALERS`

---

## 3. Corrected Leakage-Free Evaluation Protocol (CSDEI v1)

To calibrate thresholds and scalers scientifically without test leakage, `MVTec AD` poses a structural constraint: its native `train/` split contains **only normal (`good`) images**, while all labelled anomalies live in `test/`. Therefore, any protocol that selects a supervised F1-optimal threshold or scales `[min, max]` across normal + anomalous samples requires a **strictly disjoint validation partition** that never enters the test set.

### Protocol Design

| Partition | Source Data | Allowed Operations | Forbidden Operations |
|---|---|---|---|
| **Training (Memory Bank)** | Normal-only fold from `datasets/<cat>/train/good` (e.g., 80% of `train/good` if calibrating normal quantile, OR full `train/good` if validation anomalies come from a held-out anomalous calibration fold) | Feature extraction (`wide_resnet50_2`), coreset subsampling, memory-bank construction | Any exposure to validation or test images |
| **Validation / Calibration** | **Option A (Normal-only quantile + held-out normal val):** 20% held-out `train/good` split for false-alarm-rate ($\alpha$-quantile) threshold & normal-distribution scaling (zero test images touched).<br>**Option B (Stratified Test Split — Recommended for supervised F1 / Hybrid calibration):** Partition `datasets/<cat>/test` by source specimen into **Cal-Val (40%)** and **Final-Test (60%)** stratified by defect type (minimum 1–2 specimens per defect type), OR hold out `train/good` 20% + Cal-Val anomalous specimens | Fit `MinMaxScaler` / robust z-score scaler; select operating threshold ($\tau_{\text{normal-95\%}}$, $\tau_{\text{Youden}}$, or target FAR $\le 5\%$); tune hybrid routing weights | Evaluating final reported performance on this split |
| **Test (Frozen Final Evaluation)** | **Untouched Final-Test partition** (60% of `datasets/<cat>/test`, never seen during training, coreset sampling, threshold selection, or scaler fitting) + **External Domain-Shift Cohort** | Single-pass inference using **frozen** memory bank, **frozen** preprocessor, **frozen** scaler, and **frozen** threshold | Refitting thresholds, adjusting scalers, or cherry-picking categories |

### Mandatory Engineering Safeguards Before Execution
1. **Unify Preprocessing:** Verify score equivalence between `model.pre_processor` and explicit `Resize((256, 256))` before freezing the inference transform.
2. **Resolve `toothbrush` Drift:** Record explicit checkpoint SHA-256 (`models/patchcore/<cat>/.../model.ckpt`) inside any new calibration manifest so `k=5` vs `k=9` cannot silently diverge from thresholds.
3. **Report Both Threshold-Free and Threshold-Dependent Metrics:** Always report **AUROC** and **AUPRO** alongside **frozen-threshold F1, FAR, and FRR** (with bootstrap 95% CIs across test specimens), and report **Option A (unsupervised normal-quantile threshold)** separately from **Option B (stratified val-calibrated threshold)** for full transparency.
