# Phase 6B — Canonical Registry & Governance Implementation

## Modules
- `scripts/registry/canonical_registry.py`: `CanonicalModelRegistry`, SHA-256 verification, backup exclusion (`*_backup_*`, `*backup*`, `*.old`), `CLEAN_RESEARCH` quarantine, protocol compatibility, and RTX 2050 on-demand load/unload.
- `scripts/registry/preprocessing.py`: `PreprocessingConfig` and `build_patchcore_transform('patchcore_mvtec_256_rgb_v1')` shared by `train_patchcore.py` and `inference_patchcore.py`.
- `scripts/registry/calibration.py`: `RuntimeMode`, `CalibrationPolicy` (`normal_false_reject_rate`, `k = ceil((n+1)*(1-alpha))`, strict `score > threshold`), and `NOT_CALIBRATABLE_AT_TARGET_ALPHA` handling.
- `scripts/registry/model_registry.py` & `scripts/utils/scaler.py`: Updated with `RuntimeMode` (`CLEAN_RESEARCH` / `LEGACY_DEMO`), backup folder exclusion (`toothbrush_backup_k5`), and VRAM `unload()` / `clear_cache()`.
