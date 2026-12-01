# Phase 5.2 — Dataset Leakage Remediation Plan

**Date:** 2026-11-25  
**Basis:** [audit_20261125T112608Z](file:///c:/PROJECTS/Industrial-AI-QC/experiments/csdei_v1/phase4/audit_20261125T112608Z/phase4_summary.md), [leakage_audit_report.md](file:///c:/PROJECTS/Industrial-AI-QC/experiments/csdei_v1/phase4/audit_20261125T112608Z/leakage_audit_report.md)  
**Status:** Analysis & remediation design only — **zero files deleted, moved, or modified.**

---

## 1. Classification of Phase 4 Overlap Findings

The Phase 4 audit inventoried **24,604 inspection images** across 10 dataset roots (collapsing to **10,312 unique `pixel_sha256` values**), with **9,651 exact overlap groups** and **192,075 perceptual near-duplicate pairs** (`pHash <= 6`). Forensic lineage tracing across `dataset_manifest.csv` separates these into five distinct categories:

### A. Confirmed Leakage (Invalidates Reported/Claimed Independence)
1. **PatchCore Calibration on MVTec Test Set (15/15 categories):** `1,725` MVTec `test` images in `reports/raw_predictions.csv` were used both to fit `thresholds.json` + `models/scalers/*.pkl` and to compute `reports/benchmark_results.csv`.
2. **`datasets_yolo_masks` Cross-Resolution Train↔Val Leakage (Powers Hybrid `best_masks_v1.pt`):**
   - `create_dataset_from_masks_v2.py` ingested both `datasets/` (MVTec full-res) and `test_images/` (4,538 `256x256` images) and split them 80/20 independently (`7,621` train / `1,961` val) without grouping by source specimen.
   - **Measured impact:** Out of **1,961** validation images in `datasets_yolo_masks/images/val/`, **1,377 (70.2%)** have a same-category training image in `datasets_yolo_masks/images/train/` at `pHash distance <= 2` (`1,549` or **79.0%** at `pHash <= 4`), e.g. `val/bottle__broken_large__003.png` (900×900) vs `train/bottle__broken_large__test_broken_large_003.png` (256×256, `pHash_dist = 0`).
   - Furthermore, `datasets_yolo_masks` places **1,227** `mvtec_ad_raw/test` images into `train` and **340** into `val`, contaminating any downstream evaluation of `best_masks_v1.pt` on MVTec `test`.
3. **`industrial_test` (`72` images) Used as an Unseen Test Set by `test_industrial_dataset.py`:**
   - **0 / 72** images in `industrial_test` are unique! Every image (`72/72`) is pixel-identical to existing datasets:
     - `54 / 72` match `datasets_yolo_masks/images/train` (and `test_images` UNASSIGNED).
     - `13 / 72` match `datasets_yolo_masks/images/val` (and `test_images` UNASSIGNED).
     - `5 / 72` (`industrial_test/screw/{003,005,008,010,018}.png`) match `mvtec_ad_raw/test`, of which **4 are in `datasets_yolo/images/train`** (`yolo11n_mvtec73` & `yolo11s_mvtec73_v2-6` training set) and **1 is in `datasets_yolo/images/val`**.
4. **`test_images/cable/bad/test_combined_000..010.png` (`256×256`) vs `datasets/cable/test/combined/000..010.png` (`1024×1024`):**
   - Previously marked "physically different" in `cable_combined_internal_review.md` due to SHA-256 mismatch across resolutions. Perceptual hashing proves **all 11/11 pairs have `pHash distance = 0`**. Because `004.png` and `009.png` reside in `datasets_yolo/images/val`, integrating `test_combined_*` into training would leak validation specimens into `train`.

### B. Expected Dataset Conversion Overlaps (Not Internal Leakage, Must Not Cross-Compare)
1. **`datasets_yolo` (`yolo_v2`: 1,008 train + 250 val = 1,258 images):** Derived 1:1 from the `1,258` anomalous images of `mvtec_ad_raw/test`. Has **0** exact overlap with `mvtec_ad_raw/train/good`, and **0** exact train-vs-val duplicates within `datasets_yolo`. However, because its train split contains `1,008` MVTec `test` images, `yolo_v2` and `mvtec_ad_raw/test` cannot be treated as independent.
2. **`datasets_yolo_balanced` (`yolo_v3_balanced`) & `datasets_yolo_v4_targeted` (`yolo_v4_targeted`):** Derived directly from `datasets_yolo/images/train` (with `data_v4.yaml` pointing `val:` externally to `datasets_yolo/images/val`). Account for the bulk of the `2,414` `cross_dataset_version_train_overlap` and `1,417` `cross_dataset_train_vs_test` groups.
3. **`test_images/leather/Leather_1..10.png` (`10` images):** Byte-identical (`sha256` match) to `datasets/leather/test/{color,cut,fold,glue,poke}/{000,001}.png`.
4. **`test_images/screw/screw/` and `test_images/transistor/` (`793` inspection images + masks):** Nested MVTec AD copies (`533` match `mvtec_ad_raw:train`, `270` match `mvtec_ad_raw:test` across `internal_test_images`).

### C. Repeated Copies (Training-Weight Distortion, Not Val/Test Leakage)
- `datasets_yolo_v4_targeted/images/train/`: **116** `*_copyN` files.
- `datasets_yolo_balanced/images/train/`: **195** `*_aug_N` files (plus **1,203** PNG-encoded files saved with `.jpg` extensions).
- `roboflow_dataset/`: **120** `.rf.<hash>` files (`3x` Roboflow-augmented versions per source image; `105` train, `10` valid, `5` test).

### D. Near-Duplicate Review Candidates & Skipped Buckets
- **4,519 / 4,538** `256×256` PNGs in `test_images/*/{good,bad}/` have `pHash <= 6` (`4,019` have `pHash <= 2`) against same-category `mvtec_ad_raw` originals (the remaining `19` have `pHash 7..10`). Thus **nearly all of `test_images` are resized derivatives of MVTec AD**, not independent industrial captures.
- **43 / 250** `datasets_yolo/images/val` images had `pHash <= 4` to `datasets_yolo/images/train` images in the same category — inspection showed these are **distinct specimens** (`capsule__crack__011` vs `009`) on fixed-rig uniform backgrounds.
- **12 skipped large pHash buckets (>200 items):** 9 are `capsule` (211–1,353 items), 2 are `toothbrush` (301–330 items), and 1 is `electrical_wiring_faults` (210 items) — all caused by uniform backgrounds/fixed camera rigs rather than hidden duplicates.

### E. Unresolved Provenance
- `test_images/` (`5,341` images): Mixed undocumented 256×256 derivatives + nested MVTec copies + `Leather_1..10.png`.
- `industrial_test/` (`72` images): Undocumented copy collection (`100%` duplicates of `test_images` / `mvtec_ad_raw`).
- `electrical_wiring_faults/` (`300` images): `PENDING APPROVAL` (PC case domain shift, CC BY 4.0 unverified upstream).
- `roboflow_dataset/` (`120` images): `RECORDED BUT NOT VERIFIED`.

---

## 2. Remediation Plan (Non-Destructive)

1. **Quarantine Contaminated Derived Datasets as Legacy:**
   - Freeze `datasets_yolo_masks` (and `best_masks_v1.pt`), `datasets_yolo_balanced`, `datasets_yolo_v4_targeted`, `test_images`, and `industrial_test` as **historical/non-independent artifacts**; do not delete them, and do not report `datasets_yolo_masks` validation metrics or `industrial_test` results as unbiased generalisation scores.
2. **Build Source-Grouped Canonical Lineage Before Any New Split:**
   - Assign every image a `canonical_source_id` grouping all exact-byte, exact-pixel, and verified-derivative (`pHash` + same-stem/same-category visual review) copies under one root ID (see [image_lineage_design.md](file:///c:/PROJECTS/Industrial-AI-QC/experiments/csdei_v1/phase5/image_lineage_design.md)).
   - Enforce `GroupShuffleSplit` / `StratifiedGroupKFold` on `canonical_source_id` so **no original image and any resized/augmented/format-converted derivative can ever enter different splits**.
3. **Never Integrate `test_images/cable/bad/test_combined_*` as New Training Data:**
   - Update `phase1_acquisition_tracker` status in Phase 6+ planning so these 11 resized MVTec copies are flagged as `DUPLICATE_DERIVATIVE_OF_MVTEC`.
4. **Fix Extension-vs-Content Mismatches and Exclude Auxiliary Sidecars:**
   - Never copy PNG bytes onto `.jpg` filenames; exclude `.npy` and `.cache` sidecars from image counts/splits.
