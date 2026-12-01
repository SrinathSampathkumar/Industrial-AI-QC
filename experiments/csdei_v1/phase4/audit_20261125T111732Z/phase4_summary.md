# Phase 4 — Manifest & Integrity Audit Summary

**Generated (UTC):** 2026-11-25T11:23:50+00:00  
**Audit directory:** `experiments/csdei_v1/phase4/audit_20261125T111732Z/`  
**Execution mode:** Read-only across all datasets, models, configs, and prior reports.  

## Key metrics

- **Registered datasets:** 10 (existing on disk: 10)
- **Total inspection images inventoried:** 24604
- **Total non-image files (masks, labels, configs, `.npy`, `.cache`, metadata):** 30805
- **Total model artifacts fingerprinted:** 96
- **Exact duplicate groups:** `byte_identical`=9651, `pixel_identical`=9651
- **Near-duplicate perceptual candidates (manual review only):** 192075 (recorded=500)
- **Severity counts:** CRITICAL=39, HIGH=12749, MEDIUM=24, REVIEW=198, INFO=6792
- **Oversampled/augmented filenames:** `*_copyN`=116, `*_aug_N`=195, `.rf.<hash>`=120
- **PatchCore test-set threshold/scaler leakage confirmed:** True
- **Primary YOLO checkpoints distinct SHA-256:** True

## Generated deliverables in this audit directory

- `dataset_manifest.csv`
- `model_manifest.json`
- `dataset_inventory.md`
- `leakage_audit_report.md`
- `provenance_report.md`
- `phase4_summary.md`
- Supporting machine-readable artifacts: `dataset_inventory.csv`, `leakage_findings.csv`, `class_distribution.csv`, `model_configurations.csv`, `patchcore_leakage_audit.json`
