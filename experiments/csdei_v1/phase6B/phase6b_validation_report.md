# Phase 6B — Validation Report

**Generated (UTC):** 2026-11-25T12:44:39+00:00  
- Total models registered in `canonical_model_registry.json`: **81**
- Live SHA-256 disk verification: **PASS** (81/81 matched)
- Backup artifacts excluded (`EXCLUDED_BACKUP_ARTIFACT`): **5**
- Legacy quarantined entries in `legacy_artifact_quarantine_report.csv`: **76**
- YOLO smoke test: **PASS** (`ultralytics==8.4.84`)
- Preprocessing parity: `train_patchcore.py` and `inference_patchcore.py` both consume `patchcore_mvtec_256_rgb_v1`.
