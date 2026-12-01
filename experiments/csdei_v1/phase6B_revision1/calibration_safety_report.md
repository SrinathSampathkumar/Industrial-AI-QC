# Phase 6B Revision 1 — Calibration Safety & Registered Artifact Report

**Generated (UTC):** 2026-11-25T16:27:59+00:00

## 1. Numerical Safety (`scripts/registry/calibration.py`)
- `compute_normal_quantile_threshold(normal_scores, alpha=0.05)` rejects: `NaN`, `+inf`, `-inf`, empty `[]`, booleans, non-numeric items, and non-finite or out-of-range `alpha` (`not 0 < alpha < 1`).
- `classify_anomaly_score(score, threshold)` rejects `NaN`, `+inf`, `-inf`, and booleans for BOTH `score` and `threshold`.
- Finite-sample conformal order statistic `k = ceil((n + 1) * (1 - alpha))` preserved (`minimum n = 19` at `alpha = 0.05`, `toothbrush` `n = 12` stays `NOT_CALIBRATABLE_AT_TARGET_ALPHA`).
- Strict inequality `score > threshold` classifies exact ties as `Normal`.

## 2. Prohibition of Arbitrary Threshold & Scaler Injection
- `predict_image(..., mode=RuntimeMode.CLEAN_RESEARCH)` explicitly rejects numeric `calibration_threshold` and caller-supplied `scaler` instances.
- `ScoreScaler` rejects custom `scaler_dir` paths (`RegistryIntegrityError`), prohibits `models/scalers/` under `CLEAN_RESEARCH`, verifies SHA-256 BEFORE `joblib.load`, and runs `validate_loaded_scaler_object()` checking `MinMaxScaler`, `n_features_in_ == 1`, finite `data_min_`/`data_max_`/`data_range_`/`scale_`/`min_`, and `data_range_ > 0`.
- Registered threshold & scaler schema requires: `artifact_id`, `artifact_path`, `artifact_sha256`, `category`, `model_id`, `split_protocol`, `calibration_manifest_hash`, `calibration_method`, `target_normal_false_reject_rate`, `training_model_sha256`, `preprocessing_configuration`, and `creation_metadata`.
- **No thresholds or scalers were fitted in Phase 6B Revision 1.** Clean `thresholds` and `scalers` lists in `canonical_model_registry.json` remain empty (`[]`) until Phase 6C.
