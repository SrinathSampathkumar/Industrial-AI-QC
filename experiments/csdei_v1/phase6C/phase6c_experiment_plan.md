# Phase 6C — Experimental Design & Execution Plan (Preflight Only)

**Date:** 2026-11-25  
**Status:** DESIGN & PREFLIGHT ONLY — **no training started, no scalers or thresholds fitted.**  
**Governing Registry:** `experiments/csdei_v1/phase6B_revision1/canonical_model_registry.json` (`SHA-256: 9d9c94f50e03536a9a0b69308a00cf2ee1a67a5a9d8f9db0f268e0af5ccc920d`)

---

## 1. Authoritative Scope & Infrastructure

All Phase 6C experiments execute exclusively under `RuntimeMode.CLEAN_RESEARCH` using:
- **Approved Splits:** Phase 6A Revision 1 CSV manifests (`protocol_a1_standard_mvtec.csv`, `protocol_a2_normal_calibrated.csv`, `protocol_b_image_disjoint_custom.csv`).
- **Governance:** Phase 6B Revision 1 `CanonicalModelRegistry` (SHA-256 verification, unified `patchcore_mvtec_256_rgb_v1` transform, no legacy `thresholds.json` / `models/scalers/`, no V2/V3/V4/`masks_v1`/Roboflow YOLO initialization or evaluation reuse).
- **Isolated Output Root:** All future Phase 6C weights, predictions, thresholds, and registry additions write exclusively into `experiments/csdei_v1/phase6C_runs/`, preserving `models/`, `runs/`, `datasets/`, and Phases 4–6B untouched.

---

## 2. Track A — PatchCore Experiments (Two Strictly Separate Arms)

### Experiment A1 — Standard MVTec Reference (`PROTOCOL_A1_STANDARD_MVTEC_REFERENCE`)
- **Config:** [patchcore_a1_config.yaml](file:///C:/PROJECTS/Industrial-AI-QC/experiments/csdei_v1/phase6C/patchcore_a1_config.yaml)
- **Manifest:** `protocol_a1_standard_mvtec.csv` (`SHA-256: 61a6bc55...`)
- **Partition Counts:** `3,629` normal train / `0` cal / `1,725` untouched official test across 15 categories.
- **Model IDs:** `phase6c__patchcore_a1__<category>__v1` (distinct from legacy `models__patchcore__*`).
  - *Design Note:* While 14 existing A1 PatchCore checkpoints are marked `ELIGIBLE_THRESHOLD_FREE_ONLY` in Phase 6B Revision 1, rebuilding all 15 cleanly under `phase6C_runs/patchcore_a1/` with `num_neighbors=9`, `coreset_sampling_ratio=0.1`, `wide_resnet50_2`, `patchcore_mvtec_256_rgb_v1`, and PyTorch `2.5.1+cu121` resolves the `toothbrush` `k=5` vs `k=9` drift and guarantees identical provenance across all 15 categories without touching legacy checkpoints.
- **Metrics (Threshold-Free Only):** Image AUROC, Image AUPRC, Pixel AUROC, Pixel AUPRO (`FPR <= 0.30`). Operating-point accuracy/F1/FRR/FAR are prohibited.

### Experiment A2 — Normal-Only Calibrated Reference (`PROTOCOL_A2_NORMAL_ONLY_CALIBRATION_REFERENCE`)
- **Config:** [patchcore_a2_config.yaml](file:///C:/PROJECTS/Industrial-AI-QC/experiments/csdei_v1/phase6C/patchcore_a2_config.yaml)
- **Manifest:** `protocol_a2_normal_calibrated.csv` (`SHA-256: b458c002...`)
- **Partition Counts:** `2,903` normal memory-bank train / `726` disjoint normal calibration / `1,725` untouched official test.
- **Model & Threshold IDs:** `phase6c__patchcore_a2__<category>__v1`, `phase6c__thresh_a2__<category>__v1`.
- **Calibration Rule:** $k = \lceil (n + 1)(1 - \alpha) \rceil$ at target `normal_false_reject_rate` $\alpha = 0.05$, strict classification `score > threshold` (ties $\to$ `Normal`).
- **Per-Category Feasibility:** 14/15 categories (`bottle` $n=42$ through `hazelnut` $n=78$) are calibratable ($\ge 19$). **`toothbrush` ($n=12 < 19$, $k=13 > 12$) MUST remain `NOT_CALIBRATABLE_AT_TARGET_ALPHA`** (threshold-free metrics only; zero pooling or estimator fallback).
- **Strict Separation:** Never substitute A1 memory banks (`3,629` images) into A2 (`2,903` images), and never fit thresholds or scalers using the `1,725` official test split.

---

## 3. Track B — YOLO11s Clean Baseline (`CUSTOM_CSDEI_V1_INTERNAL_RESEARCH_ONLY`)

- **Config:** [yolo_protocol_b_config.yaml](file:///C:/PROJECTS/Industrial-AI-QC/experiments/csdei_v1/phase6C/yolo_protocol_b_config.yaml)
- **Manifest:** `protocol_b_image_disjoint_custom.csv` (`SHA-256: ff082628...`)
- **Partition Counts (`5,354` total):**
  - `train`: **`3,656`** images (`2,903` good background + `753` annotated defect bboxes)
  - `cal_val`: **`1,214`** images (`962` good background + `252` annotated defect bboxes)
  - `test` (frozen once-only): **`484`** images (`231` good background + `253` annotated defect bboxes)
- **Class Mapping:** `datasets_yolo/data.yaml` (`mvtec_73`, 73 classes, `SHA-256: 2232d2a7...`). Verified `1,258` non-empty defect `.txt` + `3,786` empty `.txt` + `310` absent-file normal background images (`0` missing defect labels; Ultralytics 8.4.84 treats empty & missing labels identically as 0-box backgrounds).
- **Initialization Decision:**
  - **Recommended Primary:** Fresh `yolo11s.pt` (`SHA-256: 85a76fe8...`, strictly classified `use_case="generic_pretrained_initializer"` under `CanonicalModelRegistry`, fresh 73-class detection head). Generic COCO weights contain zero MVTec images/classes and provide standard visual features necessary for low-support classes (`wood__color` n=4 train, `pill__pill_type` n=5 train; see `rare_class_policy.csv`).
  - **Prohibited:** `yolo11s_mvtec73_v2-6`, V3, V4, `best_v1.pt`, `best_masks_v1.pt`, and Roboflow 10-class `msme_defect_detection-3` are strictly rejected.
- **RTX 2050 (4 GB VRAM) Training Hyperparameters:** `imgsz=640`, `batch=4`, `nbs=64` (effective batch 64 via gradient accumulation `16`), `amp=True`, `cache=False` (critical due to `2.90 GB` available RAM), `workers=2`, `epochs=120`, `patience=30` on `cal_val`, `close_mosaic=20`, checkpoint selection strictly via `cal_val` `best.pt`.
- **Mandatory Historical Exposure Disclosure:** Every Protocol B result must explicitly state: `IMAGE_DISJOINT_NOT_SPECIMEN_DISJOINT`, `physical_specimen_identity_status=NOT_AVAILABLE`, and **`484/484` test images carry historical project exposure** (`355` prior train, `130` prior val, `484` prior test across legacy checkpoints).

---

## 4. Proposed Sequential Execution Order

1. **Step 1 (Track A1):** Sequential 15-category PatchCore A1 build + threshold-free eval (`~35–55 min`), verify SHA-256 & register clean `A1` entries. `torch.cuda.empty_cache()` between categories.
2. **Step 2 (Track A2):** Sequential 15-category PatchCore A2 build (`2,903` train) + score calibration (`726` normal `cal_val`) + single frozen `1,725`-test pass (`~35–55 min`). Enforce `toothbrush` `NOT_CALIBRATABLE_AT_TARGET_ALPHA`.
3. **Step 3 (Track B YOLO11s Seed 42):** Materialize Protocol B `train`/`cal_val`/`test` YAML view using non-destructive image links/copies into `experiments/csdei_v1/phase6C_runs/datasets_protocol_b/`, verify manifest SHA-256s, train `YOLO11s` seed `42` (`~60–90 min`), select `best.pt` on `cal_val`, run **one** frozen `test` pass (`484` images).
4. **Step 4 (Conditional Pending Approval):** Replication YOLO seeds `[123, 456]` (`~2–3 hr` additional), scratch `yolo11s.yaml` ablation (if approved), and/or Protocol B PatchCore bridge evaluation (`484` test comparison with Track B under Track 1 image-level inspection metrics).

---

## 5. Fair Comparison, Uncertainty & Failure Analysis Rules

- **No cross-metric conflation:** Never compare YOLO bbox `mAP@50` directly against PatchCore image `AUROC`. Compare Track A vs Track B strictly on **Track 1 common image-level `PASS`/`FAIL` metrics** (`AUROC`, `AUPRC`, `normal_false_reject_rate`, `miss_rate_far`, `F1`) only when evaluated on an identical test split (i.e., Protocol B PatchCore bridge vs YOLO11s Protocol B on the exact `484` test images; do NOT compare Protocol A `1,725`-image metrics directly against Protocol B `484`-image metrics!).
- **Uncertainty Quantification:** 1,000 image-level stratified bootstrap resamples on the frozen test set (`95% CI`) + optional 3-seed dispersion `[42, 123, 456]`. Notice `rare_class_policy.csv` flags **32/73 defect classes** with small test counts (2–5 images/class) for descriptive intervals only without claiming high statistical power.
- **Required Failure Analysis:** Top FP/FN specimens on A2 & Track B, 73-class + 15-category confusion breakdown, `screw__manipulated_front` (`n_test=5`) & `cable__cable_swap` (`n_test=3`) inspection, and defect-size stratification.
