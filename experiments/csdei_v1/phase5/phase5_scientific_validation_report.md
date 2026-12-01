# Phase 5 — Scientific Validation & Evaluation Integrity Report

**Date:** 2026-11-25  
**Phase 4 Input Audit:** [audit_20261125T112608Z](file:///c:/PROJECTS/Industrial-AI-QC/experiments/csdei_v1/phase4/audit_20261125T112608Z/phase4_summary.md)  
**Mode:** Analysis and experimental design only — **no training, no checkpoint edits, no dataset changes, no threshold/scaler fitting.**

---

## Executive Summary

Phase 5 investigated the scientific validity of all existing PatchCore, YOLO, Hybrid, and dataset evaluation pipelines in **Industrial-AI-QC**. We confirmed **four direct leakage or evaluation-integrity failures**, separated expected conversion overlaps from genuine leakage across **24,604** inventoried images (**10,312** unique `pixel_sha256` images), verified the exact reproducibility profile of the protected **YOLO11s V2** baseline, and designed a leakage-free dual-protocol evaluation framework (**CSDEI v1**) ready for approval before Phase 6 implementation.

---

## Deliverables Created in `experiments/csdei_v1/phase5/`

1. [patchcore_leakage_remediation_plan.md](file:///c:/PROJECTS/Industrial-AI-QC/experiments/csdei_v1/phase5/patchcore_leakage_remediation_plan.md)
2. [dataset_leakage_remediation_plan.md](file:///c:/PROJECTS/Industrial-AI-QC/experiments/csdei_v1/phase5/dataset_leakage_remediation_plan.md)
3. [image_lineage_design.md](file:///c:/PROJECTS/Industrial-AI-QC/experiments/csdei_v1/phase5/image_lineage_design.md)
4. [yolo_baseline_reproducibility.md](file:///c:/PROJECTS/Industrial-AI-QC/experiments/csdei_v1/phase5/yolo_baseline_reproducibility.md)
5. [canonical_model_registry_proposal.md](file:///c:/PROJECTS/Industrial-AI-QC/experiments/csdei_v1/phase5/canonical_model_registry_proposal.md)
6. [fair_benchmark_protocol.md](file:///c:/PROJECTS/Industrial-AI-QC/experiments/csdei_v1/phase5/fair_benchmark_protocol.md)
7. [dataset_split_strategy.md](file:///c:/PROJECTS/Industrial-AI-QC/experiments/csdei_v1/phase5/dataset_split_strategy.md)
8. [phase5_scientific_validation_report.md](file:///c:/PROJECTS/Industrial-AI-QC/experiments/csdei_v1/phase5/phase5_scientific_validation_report.md) *(this report)*

---

## Summary of Findings (A–H)

### A. Confirmed Leakage Issues
1. **PatchCore Threshold & Scaler Test-Set Leakage (`15/15` MVTec categories):** `optimize_thresholds.py` and `generate_scalers.py` fitted `models/thresholds/thresholds.json` and `models/scalers/*_scaler.pkl` directly on `reports/raw_predictions.csv` (`1,725` MVTec `test` predictions), and `benchmark_patchcore.py` evaluated `reports/benchmark_results.csv` on the exact same `1,725` rows (`15/15` exact count, min/max, and threshold match). Feature backbones (`wide_resnet50_2`) and memory banks were clean (`train/good` only), so **AUROC** is unaffected by threshold fitting, while **F1, precision, recall, accuracy, threshold, and normalized scores** are invalid `LEGACY_TEST_TUNED_RESULTS`.
2. **PatchCore `toothbrush` Checkpoint-vs-Threshold Drift:** `retrain_toothbrush.py` replaced `models/patchcore/toothbrush` (`k=5`, `AUROC=0.9194`, backed up to `toothbrush_backup_k5`) with a `k=9` model (`AUROC=0.9167`), while `thresholds.json`, `toothbrush_scaler.pkl`, and `benchmark_results.csv` still reflect the superseded `k=5` snapshot.
3. **`datasets_yolo_masks` Cross-Resolution Train↔Val Leakage (`70.2%` of `val`):** `create_dataset_from_masks_v2.py` ingested `datasets/` (full-res) and `test_images/` (`4,538` 256×256 derivatives) and split them independently 80/20. Consequently, **1,377 / 1,961** (`70.2%`) `val` images have a same-category `train` counterpart at `pHash <= 2` (`1,549 / 1,961` or `79.0%` at `pHash <= 4`), and `1,227` MVTec `test` images sit in `yolo_masks/train` (`340` in `val`). This invalidates `best_masks_v1.pt` (the deployed Hybrid YOLO detector) on MVTec evaluations.
4. **`industrial_test` (`72` images) 100% Overlap:** `0/72` images are unique (`54/72` match `yolo_masks:train`, `13/72` match `yolo_masks:val`, `5/72` match `mvtec_ad_raw:test` of which `4` are in `yolo_v2:train` used by `test_industrial_dataset.py`).
5. **`test_images/cable/bad/test_combined_000..010.png` (`256×256`):** All `11/11` have `pHash distance = 0` to `datasets/cable/test/combined/000..010.png` (`1024×1024`), refuting the prior SHA-256-only claim in `cable_combined_internal_review.md` that they were physically distinct (`004` and `009` are in `datasets_yolo/images/val`).

### B. Potential Leakage & Integrity Issues
1. **PatchCore Preprocessing Mismatch:** `inference_patchcore.py` and `generate_raw_predictions.py` set `model.pre_processor = None` and hardcode a `256×256` ImageNet resize transform instead of preserving Anomalib's training transform.
2. **YOLO11s V2 Validation Parameter Drift:** `validate_v2.py` calls `model.val()` without pinning `imgsz`, `conf`, `iou`, or `rect`, creating minor drift (`mAP50=0.7619` vs epoch 145 `0.7635` in `results.csv`).
3. **API & Router Mismatch:** `backend/app.py` / `HybridInspectionPipeline` uses `best_masks_v1.pt` (not V2); `backend/yolo_api.py` + `configs/yolo_models.yaml` points `"finetuned"` to `msme_defect_detection-3` (10 Roboflow classes) while filtering via `yolo_configs/*.yaml` (73 MVTec classes).
4. **Capsule / Toothbrush / Wiring Fixed-Rig Near-Duplicates:** `43/250` `datasets_yolo/images/val` images (`pHash <= 4` to `train`) and the `12` skipped $>200$-item pHash buckets reflect fixed camera rigs / uniform backgrounds rather than pixel copies, requiring visual confirmation where cross-split derivatives are suspected.
5. **Format/Extension Mismatch:** `1,203` PNG-encoded images in `datasets_yolo_balanced/images/train/` carry `.jpg` extensions.

### C. PatchCore Correction Strategy
- Freeze and label existing outputs as `LEGACY_TEST_TUNED_RESULTS` / `LEGACY_TEST_TUNED_THRESHOLDS` / `LEGACY_TEST_TUNED_SCALERS`.
- Re-establish training on normal-only `train/good`, calibrate thresholds + scalers strictly on a disjoint `val` fold (supporting both Option A unsupervised normal-quantile FAR calibration and Option B stratified `cal_val` F1/Youden calibration), freeze preprocessor + scaler + threshold, and evaluate once on an untouched `test` partition.

### D. YOLO Reproducibility Findings
- Protected `yolo11s_mvtec73_v2-6/weights/best.pt` (`SHA-256: e37a7cc9...`, `19,283,475` bytes, `800×800`, `73` classes, `seed=42`) is intact on `datasets_yolo` (`1,008` train / `250` val, `0` exact train/val duplicates), with `P=0.7075`, `R=0.7372`, `mAP50=0.7619`, `mAP50-95=0.4517`, `F1=0.7221`, and **0.0 recall** on `screw__manipulated_front` and `cable__cable_swap`.
- Production/API codebases do **not** run V2; a unified **Canonical Model Registry** with fail-fast SHA-256 verification and taxonomy binding is specified in [canonical_model_registry_proposal.md](file:///c:/PROJECTS/Industrial-AI-QC/experiments/csdei_v1/phase5/canonical_model_registry_proposal.md).

### E. Corrected Train / Validation / Test Strategy
- Adopt the **Dual-Protocol Strategy (Option C)** in [dataset_split_strategy.md](file:///c:/PROJECTS/Industrial-AI-QC/experiments/csdei_v1/phase5/dataset_split_strategy.md):
  - **Protocol 1 (Internal CSDEI v1):** Group all 5,354 unique MVTec originals by `canonical_source_id`, exclude `test_images/` and `industrial_test/`, split strictly by specimen into `train` / `cal_val` / `test` (plus `StratifiedGroupKFold` for rare classes and an Open-Set Unknown-Defect holdout), and retrain all baseline arms cleanly.
  - **Protocol 2 (External Domain-Shift Cohort):** Isolate verified external datasets (`electrical_wiring_faults` only upon user domain-shift + license approval) strictly for zero-shot / domain-shift stress testing.

### F. Recommended Benchmark Protocol
- Enforce compatible evaluation tracks in [fair_benchmark_protocol.md](file:///c:/PROJECTS/Industrial-AI-QC/experiments/csdei_v1/phase5/fair_benchmark_protocol.md): Track 1 (Image-level `PASS`/`FAIL`/`REVIEW`, AUROC, FAR, FRR, ECE, Brier, unknown-defect coverage), Track 2 (Box mAP50/mAP50-95, per-class AP, IoU, Hybrid suppression $\Delta\text{Recall}$), Track 3 (Pixel-AUROC, AUPRO), and Track 4 (RTX 2050 & CPU p50/p95 latency, FPS, peak VRAM, artifact MB), with 95% bootstrap CIs and McNemar's test.

### G. Remaining Scientific Blockers & Unresolved Questions
1. **Rare-Class Sample Scarcity:** Splitting MVTec anomalies 3-way leaves very few specimens for `cable__cable_swap` (12 total), `cable__combined` (11 total), `grid__broken` (12 total), `wood__hole` / `wood__combined` (~10–11). User decision needed on whether to use 3-fold/5-fold `StratifiedGroupKFold` alongside the locked primary split.
2. **External Domain-Shift & License Decisions:** Explicit user approval is required before using `electrical_wiring_faults` (PC-case domain shift, upstream CC BY 4.0 check) or acquiring external datasets (e.g., `PyScrew`, `CableInspect-AD`). Commercial deployment requires addressing MVTec AD's CC BY-NC-SA 4.0 restriction.
3. **Existing Test Suite Defect:** `tests/test_patchcore_categories.py` fails because `_PatchcoreTestDouble` lacks `.parameters()` (noted in Phase 4 `project_audit.md`; not yet fixed).

### H. Exact Next Implementation Steps (Pending Approval)
1. **Build Immutable Lineage & Split Manifests (`Phase 6A`):** Generate `image_lineage.csv` and leakage-free `csdei_v1` `train`/`cal_val`/`test` + Open-Set manifests (without modifying `datasets/` or `datasets_yolo/`).
2. **Implement Canonical Registry & Preprocessing Parity (`Phase 6B`):** Add SHA-256-checked bundle loading, exclude `*_backup_*`, fix `inference_patchcore.py` transform parity, and repair `_PatchcoreTestDouble` tests.
3. **Retrain & Calibrate Clean Baselines (`Phase 6C`):** Construct clean PatchCore & YOLO11s baselines on CSDEI v1 `train`, freeze scalers/thresholds on `cal_val`, and run the single-pass Track 1–4 benchmark on `test`.
4. **Architecture Upgrade (`Phase 6D`):** Implement and benchmark the improved parallel/abstention hybrid architecture (CSDEI) against the clean baselines.
