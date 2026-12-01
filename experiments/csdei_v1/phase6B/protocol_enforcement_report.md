# Phase 6B — Protocol Enforcement Report

**Generated (UTC):** 2026-11-25T12:44:39+00:00  
**Enforced by:** `scripts/registry/canonical_registry.py` (`CanonicalModelRegistry`)

## Approved Protocols

1. **`PROTOCOL_A1_STANDARD_MVTEC_REFERENCE`**: 3,629 normal memory-bank training images, 0 calibration images, 1,725 official test images. **Threshold-dependent inference is blocked** unless a separate approved calibration protocol is supplied.
2. **`PROTOCOL_A2_NORMAL_ONLY_CALIBRATION_REFERENCE`**: 2,903 normal memory-bank training images, 726 normal calibration images, 1,725 official test images, target `normal_false_reject_rate` $\alpha=0.05$ (`k = ceil((n+1)*(1-alpha))`). `toothbrush` ($n=12, k=13 > 12$) is enforced as `NOT_CALIBRATABLE_AT_TARGET_ALPHA` (no fallback, no pooling).
3. **`CUSTOM_CSDEI_V1_INTERNAL_RESEARCH_ONLY` (Protocol B)**: 3,656 train / 1,214 `cal_val` / 484 test (`IMAGE_DISJOINT_NOT_SPECIMEN_DISJOINT`, `physical_specimen_identity_status=NOT_AVAILABLE`, `484/484` historical project exposure). Historical/legacy checkpoints are rejected; only fresh scratch-trained clean bundles are permitted.

## Runtime Modes

- `CLEAN_RESEARCH`: Rejects all `LEGACY_TEST_TUNED_NOT_ELIGIBLE_FOR_CLEAN_EVALUATION`, `LEGACY_TEST_DERIVED_METRICS_CONTAMINATED`, `LEGACY_CONTAMINATED_SPLIT_70PCT_VAL_LEAKAGE`, `EXCLUDED_BACKUP_ARTIFACT`, and `UNCERTAIN_ARTIFACT_TOOTHBRUSH_K5_VS_K9_DRIFT` entries; verifies SHA-256 and preprocessing config.
- `LEGACY_DEMO`: Explicitly warns and tags returned outputs `runtime_mode='LEGACY_DEMO'` when legacy demo artifacts are requested; never switches silently.
