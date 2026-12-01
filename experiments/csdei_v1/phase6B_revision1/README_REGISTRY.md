# Phase 6B Revision 1 — Authoritative Canonical Model Registry Guide

## Authoritative Entry Points
- `scripts/registry/canonical_registry.py`: Sole model, threshold, and scaler governance authority (`CanonicalModelRegistry`, `AppRuntimeConfig`).
- `experiments/csdei_v1/phase6B_revision1/canonical_model_registry.json`: Active Revision 1 manifest (`phase6b_revision1.canonical_model_registry.v1`).
- `scripts/registry/model_registry.py`: Thin adapter over `CanonicalModelRegistry`; prohibits implicit `LEGACY_DEMO` defaulting and blocks legacy discovery in `CLEAN_RESEARCH`.
- `scripts/registry/calibration.py`: Strict finite-input conformal quantile calibration (`normal_false_reject_rate`, `score > threshold`, `k = ceil((n+1)*(1-alpha))`).
- `scripts/registry/preprocessing.py`: Unified `patchcore_mvtec_256_rgb_v1` transform shared by training, batch inference, and `backend/live.py`.

## Runtime Mode Contract
- **`CLEAN_RESEARCH` (safe fail-closed application default):** Requires explicit approved `protocol`, exact `model_id`, matching family/category/taxonomy, verified SHA-256, and registered threshold/scaler artifacts.
- **`LEGACY_DEMO` (explicit opt-in only):** Must be configured explicitly (`INDUSTRIAL_QC_RUNTIME_MODE=LEGACY_DEMO` or `--mode LEGACY_DEMO`); still verifies SHA-256, blocks backup artifacts and 10-class/80-class mismatches, logs visible warnings, and sets `legacy_research_prohibited=True`.
