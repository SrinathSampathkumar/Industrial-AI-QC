# Phase 6A Revision 1 — Scientific Corrections & Revalidation Report

**Generated (UTC):** 2026-11-25T12:29:10+00:00  
**Output Directory:** `experiments/csdei_v1/phase6A_revision1/`  
**Original Phase 6A (`experiments/csdei_v1/phase6A/`):** Preserved unmodified.  

## 1. Protocol A Corrections (Mutually Exclusive Official Reference Variants)

- **Protocol A1 (`protocol_a1_standard_mvtec.csv`):** Memory-bank training = **3629** (`train/good`), Calibration = **0**, Official test = **1725**, Test leakage = **0**. Reports threshold-free AUROC/AUPRO only; no threshold or scaler fitted.
- **Protocol A2 (`protocol_a2_normal_calibrated.csv`):** Memory-bank training = **2903** (`train/good`), Normal-only calibration = **726** (`train/good` held-out fold, mutually exclusive: overlap = **0**), Official test = **1725**, Test leakage = **0**. Calibration rule: target normal FAR $\alpha = 0.05$ (95th percentile of normal `cal_val` scores, frozen prior to test).

## 2. Quarantine of Legacy PatchCore Artifacts (`patchcore_artifact_eligibility.csv`)

- Total quarantined artifacts/entries: **34** (all marked `LEGACY_TEST_TUNED_NOT_ELIGIBLE_FOR_CLEAN_EVALUATION`, `permitted_in_clean_experiments=False`).
- Includes all 15 entries in `models/thresholds/thresholds.json`, all 15 `models/scalers/*_scaler.pkl`, `reports/raw_predictions.csv`, `reports/raw_predictions_week2.csv`, `reports/benchmark_results.csv`, and the `models/patchcore/toothbrush` (`k=9` vs `k=5`) drift warning.

## 3. Protocol B Terminology & Historical Test Exposure (`protocol_b_image_disjoint_custom.csv`, `historical_test_exposure_audit.csv`)

- Preserved exact Phase 6A split sizes: `train`=3656, `cal_val`=1214, `test`=484 (`0` pixel/exact cross-split leakage).
- Renamed `specimen_id` -> `source_image_id`, set `physical_specimen_identity_status = NOT_AVAILABLE`, `split_claim = IMAGE_DISJOINT_NOT_SPECIMEN_DISJOINT`, `test_claim = CUSTOM_IMAGE_DISJOINT_TEST_WITH_HISTORICAL_PROJECT_EXPOSURE`.
- **Historical exposure across all 484 Protocol B test images:**
  - Prior `train` exposure: **355**
  - Prior `val` exposure: **130**
  - Prior `test` exposure: **484**
  - **Train & Val overlap count:** **76** (proving why counts cannot simply be added)
  - **Unique union historically exposed:** **484 / 484**
- **Condition for valid future use:** Because `484/484` Protocol B test images have historical project exposure (in `mvtec_ad_raw:test`, `yolo_masks`, `yolo_v2`, etc.), this split is NEVER an untouched external test. A **new model trained strictly from scratch** on Protocol B `train` (and calibrated on `cal_val`) may use these 484 images **only as an image-disjoint internal held-out evaluation split** provided no weights/thresholds/scalers/hyperparameters fitted on those 484 images are carried over.

## 4. YOLO Normal-Image Label Semantics (`yolo_label_semantics_audit.csv`)

- Installed `ultralytics==8.4.84` loader verified (`True`): ultralytics==8.4.84: venv/Lib/site-packages/ultralytics/data/utils.py (verify_image_label: ne=1 empty, nm=1 missing -> np.zeros((0, 5))) and dataset.py (cache_labels: retains im_file as '{nm + ne} backgrounds')
- **4,096 normal (`good`) images breakdown:** {'LABEL_EXISTS_EMPTY': 3786, 'LABEL_DOES_NOT_EXIST': 310} → assigned `semantic_role = BACKGROUND_NO_OBJECTS` (0 non-empty conflicts).
- **1,258 anomalous images breakdown (bbox tolerance=1e-06):** {'LABEL_EXISTS_NON_EMPTY': 1258} (`invalid=0`).

## 5. Rare-Class Policy (`rare_class_policy.csv`)

- **5-fold cross-validation is NOT a solution to insufficient physical specimen counts**; repeated image-level CV measures split variance across the same small pool of images, not physical-specimen generalization.
- Priority low-support classes remain flagged with descriptive reporting + cautious uncertainty intervals (`cable__cable_swap`: 12 [7/2/3], `cable__combined`: 11 [7/2/2], `grid__broken`: 12 [7/2/3], `screw__manipulated_front`: 24 [14/5/5]).

## 6. Validation Outcome

- `all_checks_passed`: **True**
- See `phase6a_revision1_validation.json` and `reproducibility_manifest.json` for exact SHA-256 digests, package versions, and counts.
