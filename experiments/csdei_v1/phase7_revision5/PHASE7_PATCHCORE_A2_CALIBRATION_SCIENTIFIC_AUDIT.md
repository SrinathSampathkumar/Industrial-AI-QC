# Phase 7 Revision 5 — Scientific Audit of PatchCore Protocol A2 Normal-Only Conformal Calibration

**Audit Date (UTC):** 2026-11-30T12:00:57+00:00  
**Audit Classification:** **`PASS_WITH_LIMITATIONS`**  
**Execution Scope:** Strictly read-only inspection of source code, manifests, checkpoints, `cal_val_scores.json`, registered thresholds, and saved Phase 7 evaluation outputs. Zero retraining, zero additional inference, and zero threshold or split modifications executed.

---

## 1. Executive Summary

The registered PatchCore Protocol A2 normal-only conformal calibration pipeline at nominal `alpha = 0.05` is **correctly implemented mathematically, algorithmically, and governance-wise**, with zero calibration-to-test leakage, zero score-direction or scaling defects, exact agreement across all 14 frozen thresholds and the blocked `toothbrush` gate (`n_cal = 12 < 19`), and exact bit-for-bit reproduction of all confusion-matrix metrics in [sealed_test_results_patchcore_a2.json](file:///C:/PROJECTS/Industrial-AI-QC/experiments/csdei_v1/phase6C_runs/patchcore_a2/sealed_test_results_patchcore_a2.json).

However, the scientific audit classifies Protocol A2 as **`PASS_WITH_LIMITATIONS`** rather than an unqualified `PASS` because the elevated macro Normal False Reject Rate (**`12.17%`** across 14 calibrated categories; **`10.33%`** pooled across `455` normal test images) is **not random finite-sample variance alone**: it is driven primarily by a statistically significant positive shift between MVTec's official `train/good` normal distribution (from which `cal_val` was partitioned) and MVTec's official `test/good` normal distribution on **`carpet` (`39.29%` NFRR; `KS D = 0.4821, p = 2.35e-4`)**, **`leather` (`28.13%` NFRR; `KS D = 0.5702, p = 2.01e-6`)**, and **`wood` (`47.37%` NFRR; `KS D = 0.5295, p = 4.45e-4`)** (plus moderate shift on `zipper`, `15.63%`, `KS D = 0.4063, p = 2.62e-3`).

Crucially, raw normal test scores from threshold-free **PatchCore A1** (which uses all `3,629` `train/good` images with no `cal_val` split) show the **same upward shift on `test/good`** for `carpet`, `leather`, `wood`, and `zipper`. Across the remaining **10 non-shifted categories** (`bottle`, `cable`, `capsule`, `grid`, `hazelnut`, `metal_nut`, `pill`, `screw`, `tile`, `transistor`), the macro average NFRR is **`4.00%`**, matching expected finite-sample conformal control.

---

## 2. Calibration Implementation Source-Code Audit

Every step from split definition and preprocessing to threshold selection and test evaluation was traced in source:

1. **Normal-Only Split Creation:** [build_phase6a_manifests.py](file:///C:/PROJECTS/Industrial-AI-QC/experiments/csdei_v1/phase6A/build_phase6a_manifests.py#L337-L342) splits MVTec AD `train/good` (`3,629` images) via `StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)` into `2,903` `memory_bank_train` and `726` `normal_only_cal_val` images, exported to [protocol_a2_normal_calibrated.csv](file:///C:/PROJECTS/Industrial-AI-QC/experiments/csdei_v1/phase6A_revision1/protocol_a2_normal_calibrated.csv) via [build_phase6a_revision1.py](file:///C:/PROJECTS/Industrial-AI-QC/experiments/csdei_v1/phase6A_revision1/build_phase6a_revision1.py#L326-L378).
2. **Locked Protocol Policy & Config:** [calibration_policy.json](file:///C:/PROJECTS/Industrial-AI-QC/experiments/csdei_v1/phase6B/calibration_policy.json#L4-L16) and [patchcore_a2_config.yaml](file:///C:/PROJECTS/Industrial-AI-QC/experiments/csdei_v1/phase6C_revision1/final_approved_experiment_configs/patchcore_a2_config.yaml#L46-L65) lock `alpha = 0.05`, `RAW_ANOMALY_SCORES_ONLY`, `NO_MINMAX_OR_ROBUST_SCALER`, `k = ceil((n + 1) * (1 - alpha))`, strict `score > threshold` (ties -> Normal), `no_silent_pooling = true`, and `toothbrush` blocking.
3. **Canonical Preprocessing Parity:** [preprocessing.py](file:///C:/PROJECTS/Industrial-AI-QC/scripts/registry/preprocessing.py#L36-L72) defines `patchcore_mvtec_256_rgb_v1` (`ToImage -> ToDtype(float32, scale=True) -> Resize((256, 256), BILINEAR, antialias=True) -> Normalize(mean=(0.485,0.456,0.406), std=(0.229,0.224,0.225))`). Identical transform is executed during `cal_val` scoring ([patchcore_a2_runner_v4.py](file:///C:/PROJECTS/Industrial-AI-QC/experiments/csdei_v1/phase6C_revision4/patchcore_a2_runner_v4.py#L531), `#L689-L690`) and sealed test scoring ([patchcore_test_evaluator_v5.py](file:///C:/PROJECTS/Industrial-AI-QC/experiments/csdei_v1/phase7_revision5/patchcore_test_evaluator_v5.py#L209), `#L240-L243`).
4. **Raw Unbounded Score Computation (`cal_val` vs Test):** During `cal_val` scoring (`patchcore_a2_runner_v4.py#L677-L697`), `model.pre_processor` is temporarily set to `None` and `post_processor=False`, calling `AnomalibModule.forward` -> `PatchcoreModel.forward` -> `compute_anomaly_score`. During sealed test evaluation (`patchcore_test_evaluator_v5.py#L99,#L243`), `model.model(batch_t)` directly executes the same `PatchcoreModel.forward` -> `compute_anomaly_score`. Verified directly in installed Anomalib `2.5.0` (`torch_model.py`): `pred_score = weights * s*` where `s*` is max nearest-neighbor Euclidean patch distance (`n_neighbors=1`) weighted by `(1 - softmax(distances)[..., 0])` over `num_neighbors=9`. **No sigmoid, no logit clipping, and no batch-wise normalization occur in either `cal_val` or test `pred_score` paths.**
5. **Category Grouping, Counting & Order-Statistic Selection:** `patchcore_a2_runner_v4.py#L683-L704` iterates over `cal_val/good` per category, records finite raw scores in `<cat>/cal_val_scores.json` (`schema_version = phase6c_revision4.patchcore_a2_cal_val_scores.v1`), and calls `calibrate_category_conformal_a2` (`#L191-L316`) -> `compute_normal_quantile_threshold` in [calibration.py](file:///C:/PROJECTS/Industrial-AI-QC/scripts/registry/calibration.py#L99-L153).
6. **Strict Anomaly Comparison & Freeze Loading:** [frozen_manifest_loader.py](file:///C:/PROJECTS/Industrial-AI-QC/experiments/csdei_v1/phase7_revision5/frozen_manifest_loader.py#L178-L196) verifies checkpoint and threshold SHA-256 hashes from [patchcore_a1_a2_model_freeze_manifest.json](file:///C:/PROJECTS/Industrial-AI-QC/experiments/csdei_v1/phase7_pre_evaluation_freeze/patchcore_a1_a2_model_freeze_manifest.json); [patchcore_test_evaluator_v5.py](file:///C:/PROJECTS/Industrial-AI-QC/experiments/csdei_v1/phase7_revision5/patchcore_test_evaluator_v5.py#L152-L155,#L324-L325) applies exact strict inequality `score > threshold_value` (ties `== threshold` classified Normal).
7. **Latent Unused Helper Note:** Unused Revision 3 helper [patchcore_a2_calibration_evidence.py](file:///C:/PROJECTS/Industrial-AI-QC/experiments/csdei_v1/phase6C_revision3/patchcore_a2_calibration_evidence.py#L38,#L152,#L162) specifies `MIN_CALIBRATABLE_SAMPLES = 20` and `np.quantile(arr, 1.0 - alpha, method='higher')` (which omits the `+1` finite-sample adjustment and yielded lower quantile values than `k = ceil((n+1)*(1-alpha))` on every category). Independent verification confirms **the production A2 thresholds match `scripts/registry/calibration.py#L122,#L140` (`k = ceil((n+1)*(1-alpha))`) identically across all 14 categories, NOT `np.quantile(..., method='higher')`.**

---

## 3. Mathematical Order-Statistic Verification

In [calibration.py](file:///C:/PROJECTS/Industrial-AI-QC/scripts/registry/calibration.py#L121-L143):
- `k = math.ceil((n + 1) * (1.0 - alpha_val))` computes the 1-based upper-tail conformal order statistic.
- When `k > n` (e.g., `n = 12, alpha = 0.05 -> k = ceil(13 * 0.95) = ceil(12.35) = 13 > 12`), calibration returns `status = 'NOT_CALIBRATABLE_AT_TARGET_ALPHA'`, `threshold = None` without fallback.
- Minimum valid count for `alpha = 0.05`: `n = 19` gives `ceil(20 * 0.95) = ceil(19.0) = 19 <= 19` (exact 19th/max score); `n = 18` gives `ceil(19 * 0.95) = ceil(18.05) = 19 > 18`.
- When `k <= n`, Python sorts scores ascending (`ordered = sorted(cleaned)`) and picks zero-based index `ordered[k - 1]`, corresponding exactly to 1-based order statistic $X_{(k)}$.
- Independent IEEE-754 float vs exact `Fraction(19, 20)` checks across all 15 category sizes (`n in {12, 42, 43, 44, 45, 46, 48, 49, 53, 56, 64, 78}` plus boundary `n = 18, 19, 20`) produced zero floating-point ceil rounding errors (`k_float == k_exact`). Note `n = 45` gives float `45 + 1 = 46 -> 46 * 0.95 = 43.699999999999996`, `ceil = 44`, matching exact `43.7 -> 44`.
- Every `cal_val` score vector had zero duplicate calibration ties (`unique_cal_scores == n_cal` for all 15 categories), yielding `cal_eq_thresh_count == 1` (`score == threshold`) classified Normal under `>` so empirical `cal_val` FRR equals `(n_cal - k) / n_cal` (`1.79%–3.13% <= 5.00%`).

---

## 4. All-15-Category Calibration Sample & Threshold Table

All `cal_val` raw scores were preserved in `experiments/csdei_v1/phase6C_runs/patchcore_a2/<cat>/cal_val_scores.json`. Verification confirms `sum(n_cal) = 726`, exact agreement with `thresholds/*_threshold.json`, `thresholds/*_calibration_record.json`, and the frozen manifest, and `toothbrush` blocked (`n_cal = 12, k = 13, threshold = null`).

| Category | Train n | Cal n | Cal Min | Cal Max | Cal Median | Cal 90th | Cal 95th | Alpha | k | Selected Threshold | Status |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| bottle | 167 | 42 | 21.0066 | 36.2914 | 24.6219 | 29.2380 | 29.7783 | 0.05 | 41 | `31.559677` | `CALIBRATED_NORMAL_ONLY` |
| cable | 179 | 45 | 35.7010 | 45.9018 | 40.5327 | 43.1409 | 43.4222 | 0.05 | 44 | `44.995216` | `CALIBRATED_NORMAL_ONLY` |
| capsule | 175 | 44 | 19.8984 | 39.0476 | 24.3214 | 30.3190 | 31.8540 | 0.05 | 43 | `34.707409` | `CALIBRATED_NORMAL_ONLY` |
| carpet | 224 | 56 | 22.6599 | 29.0278 | 25.7536 | 28.0358 | 28.6291 | 0.05 | 55 | `28.837744` | `CALIBRATED_NORMAL_ONLY` |
| grid | 211 | 53 | 24.0694 | 31.5982 | 27.2438 | 30.0902 | 30.8978 | 0.05 | 52 | `31.503286` | `CALIBRATED_NORMAL_ONLY` |
| hazelnut | 313 | 78 | 29.4709 | 45.7799 | 39.6975 | 43.0731 | 44.3856 | 0.05 | 76 | `45.214748` | `CALIBRATED_NORMAL_ONLY` |
| leather | 196 | 49 | 23.2648 | 28.2411 | 24.9391 | 26.8264 | 27.2121 | 0.05 | 48 | `27.492920` | `CALIBRATED_NORMAL_ONLY` |
| metal_nut | 176 | 44 | 32.4017 | 40.4052 | 35.0822 | 38.2200 | 38.8387 | 0.05 | 43 | `40.356327` | `CALIBRATED_NORMAL_ONLY` |
| pill | 214 | 53 | 28.9405 | 37.8417 | 32.5630 | 36.3937 | 36.8175 | 0.05 | 52 | `37.679005` | `CALIBRATED_NORMAL_ONLY` |
| screw | 256 | 64 | 25.5204 | 34.2303 | 28.8309 | 31.2439 | 33.0932 | 0.05 | 62 | `33.216003` | `CALIBRATED_NORMAL_ONLY` |
| tile | 184 | 46 | 29.2953 | 43.2621 | 31.9429 | 34.1524 | 34.9689 | 0.05 | 45 | `35.758572` | `CALIBRATED_NORMAL_ONLY` |
| toothbrush | 48 | 12 | 28.7107 | 34.5754 | 30.2580 | 33.0584 | 33.7843 | 0.05 | 13 | `null` | `NOT_CALIBRATABLE_AT_TARGET_ALPHA` |
| transistor | 170 | 43 | 30.6224 | 39.7055 | 33.1415 | 36.0186 | 37.6414 | 0.05 | 42 | `39.271637` | `CALIBRATED_NORMAL_ONLY` |
| wood | 198 | 49 | 27.8418 | 35.4607 | 30.3325 | 33.4156 | 34.2120 | 0.05 | 48 | `34.840424` | `CALIBRATED_NORMAL_ONLY` |
| zipper | 192 | 48 | 19.2047 | 27.4977 | 22.2487 | 25.0744 | 26.3372 | 0.05 | 47 | `27.089703` | `CALIBRATED_NORMAL_ONLY` |
| **Total** | **2,903** | **726** | — | — | — | — | — | **0.05** | — | **14 valid + 1 null** | — |

---

## 5. Dataset Separation & Leakage Findings

- **Split Totals Verified:** Training normal = `2,903`, Calibration normal = `726`, Official test = `1,725` (`467` normal + `1,258` anomalous).
- **Identifier & Cryptographic Hash Overlaps:** `0` `source_image_id` overlaps (`train∩cal = 0`, `train∩test = 0`, `cal∩test = 0`); `0` file `sha256` overlaps across splits (`within_train_dup = 0`, `within_cal_dup = 0`, `within_test_dup = 0`); `0` raw `pixel_sha256` overlaps across or within any split.
- **Purity & Artifact Provenance:** `0` non-`good` images in `train` or `cal_val`. On-disk workspace `datasets_a2_train_cal/` contains exact `2,903` train and `726` cal_val files whose SHA-256 digests match the manifest 100% (`disk_train_cal_sha_overlap = 0`). All `726` entries in `cal_val_scores.json` match manifest `cal_val` IDs and SHA-256s 100%. Zero test images entered threshold estimation (`thresholds/*_threshold.json` created `2026-11-26`, four days prior to sealed test evaluation `2026-11-30`).
- **Physical Specimen Limitation:** `physical_specimen_identity_status = NOT_AVAILABLE` across all `5,354` manifest rows (`protocol_a2_normal_calibrated.csv`). Thus **image-disjoint and pixel-disjoint separation is confirmed**, whereas **physical-object disjointness cannot be established from available MVTec metadata**.

---

## 6. Category-Level Confusion-Matrix Counts & Score Comparisons

### 6.1 Calibration vs. Sealed Test Prediction Table (Saved Raw Predictions)

| Category | Cal n | Test Norm n | Threshold | Normal > T | NFRR | Test Anom n | Anom <= T | Miss Rate (`miss_rate_far`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| bottle | 42 | 20 | 31.5597 | 0 | 0.00% | 63 | 0 | 0.00% |
| cable | 45 | 58 | 44.9952 | 3 | 5.17% | 92 | 14 | 15.22% |
| capsule | 44 | 23 | 34.7074 | 1 | 4.35% | 109 | 42 | 38.53% |
| carpet | 56 | 28 | 28.8377 | 11 | 39.29% | 89 | 1 | 1.12% |
| grid | 53 | 21 | 31.5033 | 2 | 9.52% | 57 | 1 | 1.75% |
| hazelnut | 78 | 40 | 45.2147 | 0 | 0.00% | 70 | 0 | 0.00% |
| leather | 49 | 32 | 27.4929 | 9 | 28.12% | 92 | 0 | 0.00% |
| metal_nut | 44 | 22 | 40.3563 | 1 | 4.55% | 93 | 1 | 1.08% |
| pill | 53 | 26 | 37.6790 | 1 | 3.85% | 141 | 30 | 21.28% |
| screw | 64 | 41 | 33.2160 | 2 | 4.88% | 119 | 20 | 16.81% |
| tile | 46 | 33 | 35.7586 | 2 | 6.06% | 84 | 0 | 0.00% |
| toothbrush | 12 | 12 | `null` | `blocked` | `blocked` | 30 | `blocked` | `blocked` |
| transistor | 43 | 60 | 39.2716 | 1 | 1.67% | 40 | 3 | 7.50% |
| wood | 49 | 19 | 34.8404 | 9 | 47.37% | 60 | 0 | 0.00% |
| zipper | 48 | 32 | 27.0897 | 5 | 15.62% | 119 | 1 | 0.84% |
| **Macro Mean (14 cal)** | — | — | — | — | **12.17%** | — | — | **7.44%** |
| **Micro Pooled (14 cal)** | 714 | 455 | — | 47 | **10.33%** | 1228 | 113 | **9.20%** |

### 6.2 Post-Hoc Normal Score Distribution Diagnostics (`cal_val` vs. Official `test/good` & Threshold-Free A1)

> [!NOTE]
> Post-hoc Kolmogorov–Smirnov tests, ECDFs, and conformal Beta-Binomial tail probabilities below are exploratory diagnostics; they do not establish causality and were not used to adjust any threshold.

| Category | Cal Mean (SD) | Test Norm Mean (SD) | A1 Test Norm Mean | Cal Med -> Test Norm Med (Diff) | Cal p90 / p95 | Test Norm p90 / p95 | Test Med in Cal ECDF | Two-Sample KS D (p-val) | Conformal Exch P(FP >= obs) |
|---|---|---|---|---|---|---|---|---|---|
| bottle | 24.99 (2.96) | 25.01 (2.18) | 24.97 | 24.62 -> 24.24 (-0.38) | 29.24 / 29.78 | 28.11 / 28.24 | 45.2% | 0.1643 (`7.86e-01`) | 1.000000 |
| cable | 40.47 (2.16) | 39.86 (2.60) | 39.39 | 40.53 -> 39.25 (-1.28) | 43.14 / 43.42 | 42.00 / 44.17 | 26.7% | 0.2506 (`6.65e-02`) | 0.410015 |
| capsule | 25.13 (3.80) | 24.96 (2.99) | 23.91 | 24.32 -> 24.81 (+0.49) | 30.32 / 31.85 | 26.50 / 27.74 | 65.9% | 0.1808 (`6.34e-01`) | 0.572139 |
| carpet | 25.89 (1.54) | 28.18 (2.72) | 27.97 | 25.75 -> 27.46 (+1.71) | 28.04 / 28.63 | 31.50 / 33.06 | 80.4% | 0.4821 (`2.35e-04`) | 0.000011 |
| grid | 27.44 (1.97) | 28.26 (2.40) | 27.92 | 27.24 -> 27.69 (+0.45) | 30.09 / 30.90 | 30.97 / 32.03 | 56.6% | 0.1698 (`6.99e-01`) | 0.192213 |
| hazelnut | 39.84 (2.71) | 39.47 (2.00) | 38.90 | 39.70 -> 39.66 (-0.04) | 43.07 / 44.39 | 42.20 / 42.89 | 46.2% | 0.1564 (`4.82e-01`) | 1.000000 |
| leather | 25.06 (1.22) | 26.85 (1.22) | 26.44 | 24.94 -> 26.85 (+1.91) | 26.83 / 27.21 | 27.99 / 28.88 | 89.8% | 0.5702 (`2.01e-06`) | 0.000766 |
| metal_nut | 35.38 (2.05) | 35.88 (2.17) | 35.55 | 35.08 -> 35.60 (+0.52) | 38.22 / 38.84 | 38.68 / 39.12 | 54.5% | 0.2273 (`4.20e-01`) | 0.558974 |
| pill | 32.80 (2.27) | 32.83 (2.33) | 32.61 | 32.56 -> 32.65 (+0.09) | 36.39 / 36.82 | 35.20 / 36.93 | 50.9% | 0.1292 (`8.81e-01`) | 0.552743 |
| screw | 29.04 (1.88) | 29.50 (2.10) | 29.17 | 28.83 -> 29.26 (+0.43) | 31.24 / 33.09 | 32.48 / 33.05 | 60.9% | 0.1433 (`6.19e-01`) | 0.509731 |
| tile | 32.28 (2.23) | 32.10 (1.64) | 31.91 | 31.94 -> 31.91 (-0.04) | 34.15 / 34.97 | 33.94 / 34.99 | 47.8% | 0.0791 (`9.98e-01`) | 0.376130 |
| toothbrush | 30.88 (1.75) | 33.72 (5.96) | 33.44 | 30.26 -> 31.02 (+0.76) | 33.06 / 33.78 | 43.95 / 45.25 | 58.3% | 0.3333 (`5.36e-01`) | N/A |
| transistor | 33.64 (2.20) | 34.75 (2.29) | 34.22 | 33.14 -> 34.40 (+1.26) | 36.02 / 37.64 | 37.22 / 37.60 | 65.1% | 0.3481 (`3.16e-03`) | 0.828098 |
| wood | 30.69 (1.88) | 35.08 (4.76) | 34.99 | 30.33 -> 33.74 (+3.41) | 33.42 / 34.21 | 41.91 / 42.30 | 91.8% | 0.5295 (`4.45e-04`) | 0.000016 |
| zipper | 22.38 (2.07) | 24.88 (3.85) | 24.78 | 22.25 -> 23.95 (+1.70) | 25.07 / 26.34 | 29.09 / 32.26 | 79.2% | 0.4062 (`2.62e-03`) | 0.035182 |

---

## 7. Focused Investigation: High-NFRR Textures (`carpet`, `leather`, `wood`) vs. Nominal Object Categories (`capsule`, `pill`, `screw`)

- **`carpet` (`11/28 = 39.29%` NFRR; Miss rate `1/89 = 1.12%`):** Calibration normal mean `25.89` (`SD = 1.54`, `max = 29.03`, threshold `28.8377`), whereas official `test/good` scores shift right and widen (`mean = 28.18`, `SD = 2.72`, `median = 27.46` at the `80.4th` percentile of `cal_val`, `p95 = 33.06`, `max = 35.25`). Exact exchangeability tail probability for `>= 11/28` false rejects is **`1.09e-5`**, and post-hoc `KS D = 0.4821` (`p = 2.35e-4`). PatchCore A1 (`test_norm_mean = 27.97`) shows nearly identical upward shift.
- **`leather` (`9/32 = 28.13%` NFRR; Miss rate `0/92 = 0.00%`):** Pure positive location shift with identical spread (`SD = 1.22` in both splits): `cal_val` `mean = 25.06, median = 24.94` (`max = 28.24`, threshold `27.4929`) vs `test/good` `mean = 26.85, median = 26.85` (`89.8th` percentile of `cal_val`, `p95 = 28.88`, `max = 29.90`). Conformal tail probability under exchangeability is **`7.66e-4`**, `KS D = 0.5702` (`p = 2.01e-6`). PatchCore A1 reproduces the shift (`26.44`).
- **`wood` (`9/19 = 47.37%` NFRR; Miss rate `0/60 = 0.00%`):** Largest upward shift and variance inflation: `cal_val` `mean = 30.69, SD = 1.88, median = 30.33` (`max = 35.46`, threshold `34.8404`) vs `test/good` `mean = 35.08, SD = 4.76, median = 33.74` (`91.8th` percentile of `cal_val`, `p95 = 42.30`, `max = 45.47`). Conformal tail probability is **`1.59e-5`**, `KS D = 0.5295` (`p = 4.45e-4`), and PatchCore A1 shows the identical mean (`34.99`).
- **Contrast with `capsule` (`4.35%` NFRR), `pill` (`3.85%` NFRR), and `screw` (`4.88%` NFRR):** In all three object categories, `cal_val` and `test/good` normal distributions align closely (`KS p = 0.62–0.88`, `p_exch = 0.51–0.57`) and observed NFRR sits right below `5%`. However, **`miss_rate` is high (`38.53%` capsule `42/109`; `21.28%` pill `30/141`; `16.81%` screw `20/119`)** because normal-only `~98th`-percentile thresholds (`34.71`, `37.68`, `33.22`) fall above the lower tail of subtle defect images (`test_anom_min = 24.89`, `30.56`, `29.82`).
- **Diagnostic Synthesis across Candidate Causes:** (1) *Implementation / score-direction error*: **Refuted** (`test_anom` >> `cal_val` everywhere; AUROC `0.946–1.000`; strict `>` and raw distances verified). (2) *Data leakage*: **Refuted** (`0` overlaps). (3) *Insufficient calibration count*: **Applies strictly to blocked `toothbrush` (`n=12`)**; `carpet` (`56`), `leather` (`49`), `wood` (`49`) all have adequate `cal_val` counts (`E_exch = 3.51%–4.00%`). (4) *Finite-sample variability*: Explains small fluctuations in the 10 non-shifted categories (`0%–9.52%`, macro `4.00%`, `p_exch >= 0.19`), **not** `1.09e-5` / `7.66e-4` / `1.59e-5` events in `carpet`/`leather`/`wood`. (5) *Category-specific `train/good` vs `test/good` distribution shift*: **Strongly supported** by `KS p <= 4.45e-4`, `p_exch <= 7.66e-4`, ECDF median shifts (`80th–92nd` cal percentile), and independent confirmation in PatchCore A1.

---

## 8. Confusion-Matrix & Metric-Definition Verification

- **Exact Code Verification ([patchcore_test_evaluator_v5.py](file:///C:/PROJECTS/Industrial-AI-QC/experiments/csdei_v1/phase7_revision5/patchcore_test_evaluator_v5.py#L152-L181)):**
  - `normal_false_reject_rate = fp / (tn + fp)` (`test normal > threshold / all test normal`).
  - `miss_rate_far = fn / (tp + fn)` (`test anomaly <= threshold / all test anomaly`). Explicitly confirmed: **`miss_rate_far` is Miss Rate (False Negative Rate = `1 - Recall`), NOT conventional normal False Alarm / False Positive Rate**. Both `metrics_a2_calibrated.csv` and `sealed_test_results_patchcore_a2.json` name this column/field `miss_rate_far`.
  - `precision = tp / (tp + fp)`, `recall = tp / (tp + fn)`, `f1 = 2 * precision * recall / (precision + recall)`, `accuracy = (tp + tn) / total`.
- **Independent Recomputation from `raw_predictions_a2.csv`:** Recomputed all 14 calibrated categories (`0` boundary ties `score == threshold` in test predictions); every `tp, tn, fp, fn` count and all 6 metrics matched `sealed_test_results_patchcore_a2.json` and `metrics_a2_calibrated.csv` to `< 1e-15`:
  - **14-Category Macro Mean:** `NFRR = 12.1747%` (`0.121747`), `miss_rate_far = 7.4376%` (`0.074376`), `Precision = 0.960958`, `Recall = 0.925624`, `F1 = 0.937954`, `Accuracy = 0.914002`.
  - **14-Category Micro Pooled (`TP=1,115, TN=408, FP=47, FN=113; 455 normal, 1,228 anomalous`):** `NFRR = 10.3297%` (`0.103297`), `miss_rate_far = 9.2020%` (`0.092020`), `Precision = 0.959552`, `Recall = 0.907980`, `F1 = 0.933054`, `Accuracy = 0.904932`.

---

## 9. Statistical Assumptions, Exchangeability & Finite-Sample Validity

Under standard split-conformal theory, selecting $k = \lceil (n_{\text{cal}} + 1)(1 - \alpha) \rceil$ over normal calibration scores guarantees marginal finite-sample control

$$\mathbb{P}(S_{\text{test,normal}} > \hat{q}_k) = \frac{n_{\text{cal}} + 1 - k}{n_{\text{cal}} + 1} \le \alpha = 0.05$$

**only if** $(S_1, \dots, S_{n_{\text{cal}}}, S_{\text{test,normal}})$ are **exchangeable** given the frozen training memory bank (with probability averaged over calibration and test draws).
- **What holds in Protocol A2:** Calibration samples are strictly normal (`good`), thresholds are fixed strictly prior to sealed test evaluation (`0` test-label leakage), and train/cal/test images are cryptographically disjoint.
- **What does NOT hold universally:** (1) Conformal control does **not** guarantee `NFRR <= 5%` on every finite realized test set conditionally (for fixed calibration threshold $\hat{q}_k$, realized finite test NFRR follows a Beta-Binomial distribution centered near `(n+1-k)/(n+1) in [3.51%, 4.65%]` with substantial finite-sample dispersion when `m = 19..60`). (2) More fundamentally, `cal_val` comes from MVTec `train/good` whereas `test/good` comes from a separate MVTec evaluation session; post-hoc evidence establishes session/appearance shift violating exchangeability in `carpet`, `leather`, `wood`, and `zipper`. (3) Absence of physical-specimen metadata (`NOT_AVAILABLE`) prevents verifying specimen-level independence.

---

## 10. Frozen Artifact Integrity Verification (SHA-256)

- **Freeze Loader Verification (`load_and_verify_freeze_manifests`):** Passed (`30` checkpoints, `30` selection records, `14` A2 thresholds, `3` freeze manifests).
- **Hardened Test Ledger (`HardenedTestLedger.verify_integrity()`):** Verified intact across all `26` HMAC events (`latest_seq = 26`).


| Protected Artifact | Size (Bytes) | Verified SHA-256 |
|---|---:|---|
| [experiments/csdei_v1/phase6B_revision1/canonical_model_registry.json](file:///C:/PROJECTS/Industrial-AI-QC/experiments/csdei_v1/phase6B_revision1/canonical_model_registry.json) | 210,079 | `9d9c94f50e03536a9a0b69308a00cf2ee1a67a5a9d8f9db0f268e0af5ccc920d` |
| [experiments/csdei_v1/phase6B/canonical_model_registry.json](file:///C:/PROJECTS/Industrial-AI-QC/experiments/csdei_v1/phase6B/canonical_model_registry.json) | 166,230 | `bfac360e6bc58325355e8b68075326317d5467a88773ad9eafd9385fc7d596a1` |
| [experiments/csdei_v1/phase6B/calibration_policy.json](file:///C:/PROJECTS/Industrial-AI-QC/experiments/csdei_v1/phase6B/calibration_policy.json) | 4,058 | `bc0b288abd6a2656814bce0f9160def7cc74581b8dac6975056b79394a712007` |
| [experiments/csdei_v1/phase6B/preprocessing_registry.json](file:///C:/PROJECTS/Industrial-AI-QC/experiments/csdei_v1/phase6B/preprocessing_registry.json) | 1,011 | `545ffc7b9c7b3d7ea49ac43c03db04c389590fbf9c9183db6a4bc0df05156261` |
| [experiments/csdei_v1/phase6C_revision1/final_approved_experiment_configs/config_lock_manifest.json](file:///C:/PROJECTS/Industrial-AI-QC/experiments/csdei_v1/phase6C_revision1/final_approved_experiment_configs/config_lock_manifest.json) | 602 | `08e496352101e237a8b9ed3830a5c87c8ff1c2ee83a3b1812ad2139a16fccb9b` |
| [experiments/csdei_v1/phase6C_revision1/final_approved_experiment_configs/patchcore_a2_config.yaml](file:///C:/PROJECTS/Industrial-AI-QC/experiments/csdei_v1/phase6C_revision1/final_approved_experiment_configs/patchcore_a2_config.yaml) | 3,547 | `d2d8d3cbf1f33f8c86cd4ebb4110f3cb5c2d84e2e8d5b04c94c618add18ec331` |
| [experiments/csdei_v1/phase6C_revision1/final_approved_experiment_configs/patchcore_a1_config.yaml](file:///C:/PROJECTS/Industrial-AI-QC/experiments/csdei_v1/phase6C_revision1/final_approved_experiment_configs/patchcore_a1_config.yaml) | 2,815 | `e6dd2cf48f87e5363802210d18fa8cc69a26abef5c7eeba5bca3d50ced0bfbe6` |
| [experiments/csdei_v1/phase6A_revision1/protocol_a2_normal_calibrated.csv](file:///C:/PROJECTS/Industrial-AI-QC/experiments/csdei_v1/phase6A_revision1/protocol_a2_normal_calibrated.csv) | 2,851,291 | `b458c002260a386cec69d14d70fa5f63b401c3d1efebfe0bd440e5d008850e29` |
| [experiments/csdei_v1/phase7_pre_evaluation_freeze/freeze_manifests_sha256.json](file:///C:/PROJECTS/Industrial-AI-QC/experiments/csdei_v1/phase7_pre_evaluation_freeze/freeze_manifests_sha256.json) | 602 | `13344be3a329e93bfdcdcf9a83a721f0d2f270408722f1a6ef868fa513c08777` |
| [experiments/csdei_v1/phase7_pre_evaluation_freeze/patchcore_a1_a2_model_freeze_manifest.json](file:///C:/PROJECTS/Industrial-AI-QC/experiments/csdei_v1/phase7_pre_evaluation_freeze/patchcore_a1_a2_model_freeze_manifest.json) | 43,158 | `7d623b46ee28104189197e9731a231f9b29716359458afb594058190afaea1b7` |
| [experiments/csdei_v1/phase7_pre_evaluation_freeze/yolo_protocol_b_model_freeze_manifest.json](file:///C:/PROJECTS/Industrial-AI-QC/experiments/csdei_v1/phase7_pre_evaluation_freeze/yolo_protocol_b_model_freeze_manifest.json) | 8,714 | `b84c6a50781c7a0f08f86a073369186bcd5c4042338b74b2c14625e5fbf63822` |
| [experiments/csdei_v1/phase6C_runs/run_registries/phase6c_patchcore_a2_normal_cal_v1_run_registry.json](file:///C:/PROJECTS/Industrial-AI-QC/experiments/csdei_v1/phase6C_runs/run_registries/phase6c_patchcore_a2_normal_cal_v1_run_registry.json) | 129,253 | `cce820b44108af68f88c6c39ac915ee4da251a3f684a3a48ce2faefa7d702070` |
| [experiments/csdei_v1/phase6C_runs/patchcore_a2/training_summary_a2.json](file:///C:/PROJECTS/Industrial-AI-QC/experiments/csdei_v1/phase6C_runs/patchcore_a2/training_summary_a2.json) | 21,618 | `f24ef37afb780d39d094970aaba93140c8aa3b2219d049a2aca5c65f496f324e` |
| [experiments/csdei_v1/phase6C_runs/patchcore_a2/training_summary_a2_progress.json](file:///C:/PROJECTS/Industrial-AI-QC/experiments/csdei_v1/phase6C_runs/patchcore_a2/training_summary_a2_progress.json) | 19,593 | `91e63f6e603e10d8d9d32493a22c53abff354d6ba8111e64ed189a1a5e969973` |
| [experiments/csdei_v1/phase6C_runs/patchcore_a2/sealed_test_results_patchcore_a2.json](file:///C:/PROJECTS/Industrial-AI-QC/experiments/csdei_v1/phase6C_runs/patchcore_a2/sealed_test_results_patchcore_a2.json) | 531,624 | `0d9d16aa9c4ef3d90a3d922fa5370f6ca1ae5a61965040448990eaf7c758d052` |
| [experiments/csdei_v1/phase6C_runs/patchcore_a2/raw_predictions_a2.csv](file:///C:/PROJECTS/Industrial-AI-QC/experiments/csdei_v1/phase6C_runs/patchcore_a2/raw_predictions_a2.csv) | 138,750 | `02610932acaa19c824f1a526fa5f98e246a0d266b6443eb9e59c63219f4fa213` |
| [experiments/csdei_v1/phase6C_runs/patchcore_a2/metrics_a2_calibrated.csv](file:///C:/PROJECTS/Industrial-AI-QC/experiments/csdei_v1/phase6C_runs/patchcore_a2/metrics_a2_calibrated.csv) | 3,948 | `e2372960d6e7a79b3b993dd990474c3d42461b90090df7dc296b5c672a8e0969` |
| [experiments/csdei_v1/phase6C_runs/patchcore_a2/patchcore_a2_outputs_sha256_manifest.json](file:///C:/PROJECTS/Industrial-AI-QC/experiments/csdei_v1/phase6C_runs/patchcore_a2/patchcore_a2_outputs_sha256_manifest.json) | 1,931 | `b577ec00df587ed17df52684576b8f7bee11f9c726e355e9283dd1bd1caabe96` |
| [experiments/csdei_v1/phase6C_runs/patchcore_a1/sealed_test_results_patchcore_a1.json](file:///C:/PROJECTS/Industrial-AI-QC/experiments/csdei_v1/phase6C_runs/patchcore_a1/sealed_test_results_patchcore_a1.json) | 450,358 | `b7e93f402c44d16c4595788597c5251da4e261ccf127941ddfad20c1f7b6cfdc` |
| [experiments/csdei_v1/phase6C_runs/patchcore_a1/metrics_a1_threshold_free.csv](file:///C:/PROJECTS/Industrial-AI-QC/experiments/csdei_v1/phase6C_runs/patchcore_a1/metrics_a1_threshold_free.csv) | 1,900 | `8b9cdb3f4c02af7a0cfedae08cf4b3c3b86299f5811f8da7a90007d08f53add1` |
| [experiments/csdei_v1/phase6C_runs/patchcore_a1/raw_predictions_a1.csv](file:///C:/PROJECTS/Industrial-AI-QC/experiments/csdei_v1/phase6C_runs/patchcore_a1/raw_predictions_a1.csv) | 129,789 | `8dac4d963d9f4a88e13b4063af4970606e46ea16e32d65411f7c0a7d5d8652db` |
| [experiments/csdei_v1/phase6C_runs/patchcore_a1/supplemental_pixel_auroc_addendum_v5/sealed_test_results_patchcore_a1_pixel_auroc_addendum.json](file:///C:/PROJECTS/Industrial-AI-QC/experiments/csdei_v1/phase6C_runs/patchcore_a1/supplemental_pixel_auroc_addendum_v5/sealed_test_results_patchcore_a1_pixel_auroc_addendum.json) | 461,177 | `82dc0e9e09634c6a95110dbec71ec3529cb19766c2bed0a0f5cdc31d044ce840` |
| [experiments/csdei_v1/phase6C_runs/patchcore_a1/supplemental_pixel_auroc_addendum_v5/metrics_a1_threshold_free_corrected_addendum.csv](file:///C:/PROJECTS/Industrial-AI-QC/experiments/csdei_v1/phase6C_runs/patchcore_a1/supplemental_pixel_auroc_addendum_v5/metrics_a1_threshold_free_corrected_addendum.csv) | 2,467 | `bfacbd27bbc2afb9a4b2086a6717bf5fe516ba91ab2e90a416665f0501e5faa0` |
| [experiments/csdei_v1/phase6C_runs/patchcore_a1/supplemental_pixel_auroc_addendum_v5/addendum_sha256_manifest.json](file:///C:/PROJECTS/Industrial-AI-QC/experiments/csdei_v1/phase6C_runs/patchcore_a1/supplemental_pixel_auroc_addendum_v5/addendum_sha256_manifest.json) | 1,722 | `695d918785b7d3bbccc7f3128ac8de47ad580479aa54e5e80faec627d7ed1853` |
| [experiments/csdei_v1/phase6C_runs/patchcore_a1/supplemental_pixel_auroc_addendum_v5/addendum_provenance_record.json](file:///C:/PROJECTS/Industrial-AI-QC/experiments/csdei_v1/phase6C_runs/patchcore_a1/supplemental_pixel_auroc_addendum_v5/addendum_provenance_record.json) | 1,293 | `2cb91781bd3eff4cb254a7158291d6211b25a3a9f6e9fc416eb519b8717ac988` |
| [experiments/csdei_v1/phase6C_runs/yolo_protocol_b/eval_results_protocol_b.json](file:///C:/PROJECTS/Industrial-AI-QC/experiments/csdei_v1/phase6C_runs/yolo_protocol_b/eval_results_protocol_b.json) | 395,942 | `d912c5d549819b0b821fe3a8ca8439831e7ae7d062110de0f5af7d4ae86d1c39` |
| [experiments/csdei_v1/phase6C_runs/sealed_test_gate/hardened_test_ledger.jsonl](file:///C:/PROJECTS/Industrial-AI-QC/experiments/csdei_v1/phase6C_runs/sealed_test_gate/hardened_test_ledger.jsonl) | 38,289 | `176a39e75a0605963a91623d7891f734ee356246e327ba2e07a948f5df27fe37` |
| [experiments/csdei_v1/phase6C_runs/sealed_test_gate/audit_anchor.json](file:///C:/PROJECTS/Industrial-AI-QC/experiments/csdei_v1/phase6C_runs/sealed_test_gate/audit_anchor.json) | 372 | `45c1d7f24c345c7c17c8720ef480889ebd5d51454f518d2335fc3d246d78ce08` |

---

## 11. Scientific Limitations

1. **Non-Exchangeability Between `train/good` and `test/good` in Texture Categories:** Causes 28%–47% NFRR on `leather`, `carpet`, and `wood` under fixed normal-only `train/good` calibration.
2. **Toothbrush Non-Calibratability at `alpha = 0.05`:** `n_cal = 12 < 19` makes operating-point evaluation mathematically unachievable at `<= 5%` without violating protocol rules.
3. **Missing Physical Specimen IDs:** `physical_specimen_identity_status = NOT_AVAILABLE` across all 5,354 MVTec images.
4. **Normal-Only Tail Calibration Blindness to Subtle Defects:** Without anomalous validation calibration, `~98th`-percentile normal thresholds incur `15.22%–38.53%` miss rates on `cable`, `screw`, `pill`, and `capsule`.
5. **Unused Rev 3 Calibration Module Discrepancy:** `experiments/csdei_v1/phase6C_revision3/patchcore_a2_calibration_evidence.py` retains `MIN_CALIBRATABLE_SAMPLES=20` and `np.quantile(..., method='higher')` (not executed in production A2).

---

## 12. Specific Findings Summary with Source References

- **F1 (Implementation Soundness):** `scripts/registry/calibration.py#L121-L153` and `patchcore_a2_runner_v4.py#L234,#L677-L697` implement exact finite-sample conformal order-statistic selection (`k = ceil((n+1)*(1-alpha))`), strict `>` tie handling, and raw `PatchcoreModel.forward` distances (`weights * s*`).
- **F2 (Threshold & Count Parity):** All `726` calibration scores in `cal_val_scores.json` (`15` categories), all `14` `thresholds/*_threshold.json`, and `toothbrush` (`n=12, k=13 -> null`) match exact recomputation.
- **F3 (Zero Leakage):** `protocol_a2_normal_calibrated.csv` and disk workspace `datasets_a2_train_cal/` show `0` cross-split ID, file SHA-256, and pixel SHA-256 overlaps, with `0` anomalies in train/cal.
- **F4 (High-NFRR Root Cause):** Statistically significant upward normal-score shifts between `cal_val` (`train/good`) and official `test/good` in `carpet` (`p_KS = 2.35e-4, p_exch = 1.09e-5`), `leather` (`p_KS = 2.01e-6, p_exch = 7.66e-4`), and `wood` (`p_KS = 4.45e-4, p_exch = 1.59e-5`), independently mirrored in PatchCore A1.
- **F5 (Metric Integrity):** `patchcore_test_evaluator_v5.py#L152-L181` accurately implements all confusion-matrix metrics (`miss_rate_far = FN / (TP + FN)` verified as miss rate). Macro (`12.17%` NFRR) and micro (`10.33%` NFRR) metrics match `raw_predictions_a2.csv` bit-for-bit.
- **F6 (Unused Helper Discrepancy):** `patchcore_a2_calibration_evidence.py#L38,#L152,#L162` differs from production `scripts/registry/calibration.py`; inactive in frozen A2 run.

---

## 13. Final Audit Classification

**FINAL CLASSIFICATION: `PASS_WITH_LIMITATIONS`**
