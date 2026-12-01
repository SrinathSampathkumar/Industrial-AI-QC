# Phase 5.2 — Image Lineage Table Design

**Date:** 2026-11-25  
**Source Manifest:** [dataset_manifest.csv](file:///c:/PROJECTS/Industrial-AI-QC/experiments/csdei_v1/phase4/audit_20261125T112608Z/dataset_manifest.csv) (`24,604` inspection images → `10,312` unique `pixel_sha256` values)  
**Status:** Schema and lineage specification only (no dataset modification).

---

## 1. Why a Source-Grouped Lineage Table Is Required

Phase 4/5 forensics proved that SHA-256 and even `pixel_sha256` miss **cross-resolution derivatives** (e.g., `1024×1024` MVTec PNG vs `256×256` `test_images` PNG at `pHash_dist = 0`, or `.rf.<hash>` Roboflow crops/flips). A canonical image lineage table (`image_lineage.parquet` / `image_lineage.csv`, planned under a future `experiments/csdei_v1/manifests/` build step) unifies every file record under a **root source specimen identity**.

---

## 2. Schema Specification (13 Required Columns + Grouping Key)

| Column | Type | Definition & Derivation Rule |
|---|---|---|
| `canonical_image_id` | `string` (PK per unique pixel artifact, e.g. `px_<pixel_sha256[:16]>`) | Deterministic identifier for each unique decoded RGB pixel array (`10,312` distinct IDs across current 24,604 files) |
| `canonical_source_id` | `string` (Group key for splitting) | Connected-component ID linking `canonical_image_id` across exact hashes + verified derivative edges (`pHash_dist <= 6` + human/stem confirmation, or `.rf.` source stem) so all resolutions/augmentations share one split group |
| `sha256` | `string[64]` | Raw file byte SHA-256 |
| `pixel_hash` | `string[64]` | Decoded RGB pixel SHA-256 (`RGB:{W}x{H}:{bytes}`) |
| `perceptual_hash` | `string[16]` | 64-bit DCT pHash hex (`phash64`) |
| `original_source` | `string` | Root origin: `MVTec_AD`, `Roboflow_MSME_v1`, `Kaggle_EWF`, `Derived_256px_MVTec_Candidate`, or `UNKNOWN` |
| `dataset_location` | `string` | Repository relative path (e.g. `datasets/cable/test/combined/000.png`) |
| `original_category` | `string` | Product category (`bottle`..`zipper`, `electrical_wiring`, `msme_roboflow`, or `UNKNOWN`) |
| `defect_class` | `string` | Scoped defect class (`category__defect`, `good`, `misrouted`, or `UNKNOWN`) |
| `split_assignment` | `string` | Declared partition in that dataset (`train`, `val`, `valid`, `test`, `train01`, `val01`, `test01`, `UNASSIGNED`, `UNKNOWN`) |
| `used_for_training` | `bool` | `True` if present in `train`/`train01` of any dataset used by a trained experiment |
| `used_for_validation` | `bool` | `True` if present in `val`/`valid`/`val01` of any dataset used by a trained experiment |
| `used_for_testing` | `bool` | `True` if present in `test`/`test01` (or `reports/raw_predictions.csv` / `industrial_test`) |
| `experiments_used_in` | `string` (semicolon-delimited) | Experiment IDs whose training/val/test/calibration consumed this image or its `canonical_source_id` |

---

## 3. Observed Lineage Map Across Repository Datasets

| Source Cohort | Image Count | Unique `pixel_sha256` | MVTec Train Match | MVTec Test Match | Experiments Consuming This Cohort |
|---|---:|---:|---:|---:|---|
| `mvtec_ad_raw` (`datasets/`) | 5,354 | 5,354 | 3,629 | 1,725 | `patchcore_*` (train=`train/good`, leaked cal/test=`test/*`); `yolo_v2/v3/v4` (from `test` anomalous); `yolo11n_masks_v1` |
| `yolo_v2` (`datasets_yolo/`) | 1,258 | 1,258 | 0 | 1,258 | `yolo11n_mvtec73`, `yolo11s_mvtec73_v2-6` (train=1,008, val=250) |
| `yolo_v3_balanced` (`datasets_yolo_balanced/`) | 1,453 | 1,258 | 0 | 1,258 | `yolo11s_mvtec73_v3_balanced`, `yolo11s_mvtec73_v3_960` |
| `yolo_v4_targeted` (`datasets_yolo_v4_targeted/`) | 1,124 | 1,008 | 0 | 1,008 | `yolo11s_mvtec73_v4_targeted` (val points to `datasets_yolo/images/val`) |
| `yolo_masks` (`datasets_yolo_masks/`) | 9,582 | 9,582 | 3,477 | 1,567 | `yolo11n_masks_v1` → `best_masks_v1.pt` (mixed MVTec + 4,538 `test_images` 256×256 derivatives) |
| `internal_test_images` (`test_images/`) | 5,341 | 5,341 | 533 | 270 | `yolo11n_masks_v1` (`4,538` 256×256 + nested MVTec); `10` `Leather_*.png` byte-identical to MVTec `test` |
| `industrial_test` (`industrial_test/`) | 72 | 72 | 0 | 5 | `scripts/testing/test_industrial_dataset.py` (`54` in `yolo_masks:train`, `13` in `yolo_masks:val`, `5` in `mvtec:test`) |
| `roboflow_dataset` (`roboflow_dataset/`) | 120 | 120 | 0 | 0 | `msme_defect_detection-3` (10-class YOLO API) |
| `electrical_wiring_faults` | 300 | 300 | 0 | 0 | **None** (isolated; `PENDING APPROVAL`) |

---

## 4. Specimen-Level Exposure Rule for Future Experiments

Every candidate test image in **CSDEI v1** must satisfy:
$$\text{experiments\_used\_in}(\text{canonical\_source\_id}) \cap \text{Training/Calibration} = \emptyset$$
Because `mvtec_ad_raw` images (and their `test_images` 256×256 derivatives) have already been exposed across V2, V3, V4, `masks_v1`, and PatchCore test-tuned calibration, **a new random split of existing MVTec derivatives alone does not constitute an untouched external test set** — any fresh split on existing MVTec specimens must retrain all baselines from scratch on the new train partition while documenting prior human/hyperparameter exposure.
