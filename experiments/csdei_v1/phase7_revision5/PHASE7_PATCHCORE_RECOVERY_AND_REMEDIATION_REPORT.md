# Phase 7 Revision 5 — PatchCore Remediation, Staging Fix, & Ledger Recovery Report

- **Project:** Industrial AI Predictive Quality Control (`C:\PROJECTS\Industrial-AI-QC`)
- **Date (UTC):** 2026-11-30
- **Gate / Execution Status:** **STOPPED — ZERO NEW TEST INFERENCE EXECUTED** (`YOLO_PROTOCOL_B` completed & preserved; `PATCHCORE_A1` raw outputs completed & preserved; `PATCHCORE_A2` held in `FAILED_REQUIRES_REVIEW` at seq 19 awaiting separate human authorization)

---

## 1. Root Cause of PatchCore AUROC / AUPR Metric Saturation

In the initial Revision 5 implementation of [`patchcore_test_evaluator_v5.py`](file:///C:/PROJECTS/Industrial-AI-QC/experiments/csdei_v1/phase7_revision5/patchcore_test_evaluator_v5.py), unbounded PatchCore Euclidean k-NN anomaly distances (`[20.63, 85.12]` in `PATCHCORE_A1`) were passed directly to Anomalib `2.5.0`'s `_AUROC` and `_AUPR` classes (`torchmetrics.classification.roc.BinaryROC` and `BinaryPrecisionRecallCurve`). Whenever predictions fall outside `[0, 1]`, TorchMetrics automatically applies `torch.sigmoid(preds)` prior to ROC/PR binning. In IEEE-754 float32 arithmetic, `sigmoid(x) == 1.0` bit-for-bit for all `x >= 17.0`, collapsing both normal and anomalous predictions to uniform `1.0` and silently producing fake `image_auroc = 0.5000`, `image_auprc = 0.8615` (`(1 + prevalence)/2`), and saturated `pixel_auroc = 0.5610`. Conversely, Anomalib `_AUPRO(fpr_limit=0.30)` sorts predictions directly via `torch.argsort(..., descending=True)` without `sigmoid` and produced valid results (`mean = 0.928889`).

---

## 2. Corrected Metric Implementation ([`patchcore_test_evaluator_v5.py`](file:///C:/PROJECTS/Industrial-AI-QC/experiments/csdei_v1/phase7_revision5/patchcore_test_evaluator_v5.py))

`_AUROC` and `_AUPR` have been replaced with explicit raw-score metric helpers using `scikit-learn` on complete-category `float64` arrays:
- **`image_auroc`:** `_compute_raw_auroc(img_score_np, img_target_np, ...)` -> `sklearn.metrics.roc_auc_score(y, s64)` on raw unbounded image anomaly scores.
- **`image_auprc`:** `_compute_raw_auprc(img_score_np, img_target_np, ...)` -> `sklearn.metrics.average_precision_score(y, s64)` on raw unbounded image anomaly scores.
- **`pixel_auroc`:** `_compute_raw_auroc(pix_map_flat, pix_mask_flat, ...)` -> `sklearn.metrics.roc_auc_score(y_pix, s64_pix)` across the full-category flattened `float64` raw anomaly maps (no per-batch scaling, no `sigmoid`, no label-dependent transformation).
- **`pixel_aupro_fpr030`:** Preserved via `anomalib.metrics.aupro._AUPRO(fpr_limit=0.30)` using exact global descending rank ordering on raw anomaly maps.
- **Protocol A2 Decision Rule:** Raw `pred_score` values are completely untouched for `score > threshold` comparisons via registered `alpha=0.05` conformal thresholds (`14` calibrated categories; `toothbrush` remains blocked as `NOT_CALIBRATABLE_AT_TARGET_ALPHA`).

---

## 3. Corrected Windows Staging Promotion ([`hardened_test_staging_v5.py`](file:///C:/PROJECTS/Industrial-AI-QC/experiments/csdei_v1/phase7_revision5/hardened_test_staging_v5.py))

`_promote_staging_dir_windows_safe(tmp_stage, staging_dir, max_attempts=8, initial_delay_s=0.25, backoff_factor=1.75)`:
- Validates `tmp_stage` and `STAGING_MANIFEST.json` before promotion.
- Checks `if staging_dir.exists() or staging_dir.is_symlink(): raise FileExistsError(...)` before every attempt (never overwrites an existing stage or symlink).
- Verifies no symlinks along `staging_dir.parent`.
- Retries atomic `os.replace(tmp_stage, staging_dir)` with `gc.collect()` and exponential backoff ONLY on Windows transient `PermissionError` (`winerror in {None, 5, 32, 33}`).
- Verifies post-promotion invariants (`staging_dir.is_dir()`, `STAGING_MANIFEST.json` present, `tmp_stage` absent).
- Fails closed as `TestStagingV5Error` if bounded retries exhaust (never silently ignores `PermissionError`), cleaning up only *this* attempt's `tmp_stage` (`if tmp_stage.exists(): shutil.rmtree(...)`) while preserving any pre-existing failed evidence and ledger records.

---

## 4. Documented Human-Reviewed PatchCore A1 Pixel-AUROC Re-Evaluation Plan (NOT EXECUTED)

- **Preserved Valid A1 Metrics Already Established:**
  - `raw_predictions_a1.csv` (`8dac4d963d9f4a88e13b4063af4970606e46ea16e32d65411f7c0a7d5d8652db`) is uncorrupted (`1,725` raw image scores):
    - **Verified Mean Image AUROC:** `0.982234`
    - **Verified Mean Image AUPRC:** `0.993433`
  - **Verified Mean Pixel AUPRO (`fpr_limit=0.30`):** `0.928889`
- **Gap:** Exact per-pixel `pixel_auroc` cannot be computed post-hoc because 256×256 per-pixel maps were not persisted to disk.
- **Why Direct Re-Run Through `PATCHCORE_A1` Is Blocked:** `PATCHCORE_A1` (`inv_phase6c_patchcore_a1_mvtec_ref_v1_fb08becf37`) is sealed in terminal state `COMPLETED` (`HardenedTestLedger` seq `8..14`), historical outputs must not be overwritten, and ledger history must never be deleted.
- **Approved Addendum Plan (Pending Separate Human Authorization):**
  1. Keep `sealed_test_results_patchcore_a1.json`, `raw_predictions_a1.csv`, `metrics_a1_threshold_free.csv`, and ledger events `8..14` byte-identical.
  2. Authorize a read-only supplemental addendum script under `phase7_revision5/` reading solely the 15 frozen `PATCHCORE_A1` `model.pt` checkpoints (hashes in `patchcore_a1_a2_model_freeze_manifest.json`) and the SHA-256-verified official MVTec staged files (`staged_patchcore_a1_inv_phase6c_patchcore_a1_mvtec_ref_v1_fb08becf37/STAGING_MANIFEST.json`, SHA `95c7ab7b9d37c05b66adccf709dd5e8a140509f4c6e371abc172e0535b4bd9c1`) against `protocol_a1_standard_mvtec.csv` (`61a6bc5591f58af3357c42c33906466c0fa4321f8adcbb1267b5430bf814ffd1`).
  3. Compute exact full-category float64 `image_auroc`, `image_auprc`, `pixel_auroc`, and `_AUPRO(fpr_limit=0.30)`, verify exact reproduction of `image_auroc=0.982234`, `image_auprc=0.993433`, and `pixel_aupro_fpr030=0.928889`, and write non-overwriting addendum files (`sealed_test_results_patchcore_a1_pixel_auroc_addendum.json` and `metrics_a1_threshold_free_corrected_addendum.csv`) recorded under an isolated addendum ledger entry.

---

## 5. Documented PatchCore A2 Ledger Recovery Plan (NOT EXECUTED)

- **Target Invocation:** `inv_phase6c_patchcore_a2_normal_cal_v1_c9cc42983a`
- **Current Ledger State:** `FAILED_REQUIRES_REVIEW` (seq `15..19` in `hardened_test_ledger.jsonl`)
- **Supported Ledger Transition ([`hardened_test_ledger.py#L65`](file:///C:/PROJECTS/Industrial-AI-QC/experiments/csdei_v1/phase6C_revision3/hardened_test_ledger.py#L65), [`L307-L309`](file:///C:/PROJECTS/Industrial-AI-QC/experiments/csdei_v1/phase6C_revision3/hardened_test_ledger.py#L307-L309)):**
  `FAILED_REQUIRES_REVIEW -> PENDING` (requires non-empty `payload["review_justification"]` on the **exact same** `invocation_id`), followed by `PENDING -> AUTHORIZED`. Implemented cleanly via `--recover-invocation-id` and `--review-justification` in [`test_evaluation_runner_v5.py`](file:///C:/PROJECTS/Industrial-AI-QC/experiments/csdei_v1/phase7_revision5/test_evaluation_runner_v5.py).
- **Prepared Human-Review Justification:**
  > Invocation `inv_phase6c_patchcore_a2_normal_cal_v1_c9cc42983a` failed during filesystem staging (`PermissionError: [WinError 5] Access is denied` on `os.replace(tmp_stage, staging_dir)` at `hardened_test_staging_v5.py#L300`) due to a transient Windows directory handle lock immediately after copying the 2,983 PatchCore A2 test files. `EVALUATION_RUNNING` was never entered and **zero PatchCore A2 test inference or threshold evaluation occurred**. The temporary staging directory rolled back cleanly, leaving zero staged test artifacts for this invocation. All 15 frozen PatchCore A2 checkpoints, all 14 normal-only conformal `alpha=0.05` calibration thresholds, and the `toothbrush` `NOT_CALIBRATABLE_AT_TARGET_ALPHA` block remain intact and unmodified. With `_promote_staging_dir_windows_safe` retry logic and raw float64 AUROC/AUPRC metric calculation repaired and verified, resuming `inv_phase6c_patchcore_a2_normal_cal_v1_c9cc42983a` via `FAILED_REQUIRES_REVIEW -> PENDING` does not constitute cherry-picking or multiple-testing on test results and is methodologically justified.

- **Exact Supported Future Execution Command (DO NOT RUN WITHOUT SEPARATE HUMAN AUTHORIZATION):**
```powershell
.\venv\Scripts\python.exe experiments\csdei_v1\phase7_revision5\test_evaluation_runner_v5.py `
  --experiment PATCHCORE_A2 `
  --execute `
  --human-authorized-by "project_owner" `
  --authorization-reason "Explicit human authorization to recover and execute PatchCore A2 sealed test evaluation after Windows WinError 5 staging failure and AUROC/AUPR metric fix." `
  --recover-invocation-id "inv_phase6c_patchcore_a2_normal_cal_v1_c9cc42983a" `
  --review-justification "Approved recovery: WinError 5 occurred at staging os.replace before EVALUATION_RUNNING; zero A2 inference executed; tmp_stage rolled back cleanly; all 15 checkpoints and 14 thresholds intact; raw AUROC/AUPR and Windows staging retry fixed."
```

---

## 6. Preservation & Verification Summary

- All `56` regression tests (22 Phase 7 Rev 5 + 34 Phase 6C Rev 3/4/5) passed (`0` failures, `0` skips).
- All completed YOLO Protocol B outputs (`eval_results_protocol_b.json`), PatchCore A1 outputs (`sealed_test_results_patchcore_a1.json`, `raw_predictions_a1.csv`, `metrics_a1_threshold_free.csv`), ledger files (`hardened_test_ledger.jsonl`, `audit_anchor.json`, `ledger_hmac.key`), frozen checkpoints, 14 calibrated thresholds, freeze manifests, and immutable baseline registry remain byte-identical.
