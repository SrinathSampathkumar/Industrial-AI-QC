# Phase 4 — Provenance & Licensing Report

**Generated (UTC):** 2026-11-25T11:31:49+00:00  

## Provenance status definitions

- `VERIFIED`: Local licence/provenance files or deterministic local derivation script verified in-repo.
- `RECORDED BUT NOT VERIFIED`: Source/licence text recorded locally (e.g. Roboflow README or mixed dataset report), not independently verified upstream.
- `PENDING APPROVAL`: External/internal candidate cohort awaiting explicit user domain-shift, semantic, or integration approval.
- `REJECTED`: Explicitly disqualified in repository screening reports.
- `UNKNOWN`: No authoritative origin or licensing record present in repository.

## Registered dataset provenance & file counts

| Dataset | Source | Recorded licence | Provenance status breakdown (files) |
|---|---|---|---|
| `mvtec_ad_raw` | MVTec AD (local license.txt/readme.txt present) | CC BY-NC-SA 4.0 (non-commercial research; verify commercial terms) | `VERIFIED`=6644 |
| `yolo_v2` | Derived from local MVTec AD via scripts/dataset_tools/convert_mvtec_to_yolo.py | inherits MVTec AD CC BY-NC-SA 4.0 | `VERIFIED`=3779 |
| `yolo_masks` | Mixed: MVTec AD (datasets/) + undocumented internal test_images/ via create_dataset_from_masks_v2.py | mixed; MVTec CC BY-NC-SA 4.0 + unverified internal test_images | `RECORDED BUT NOT VERIFIED`=28751 |
| `yolo_v3_balanced` | Derived from datasets_yolo via tools/create_balanced_dataset.py | inherits MVTec AD CC BY-NC-SA 4.0 | `VERIFIED`=2909 |
| `yolo_v4_targeted` | Derived from datasets_yolo via tools/run_v4_pipeline.py | inherits MVTec AD CC BY-NC-SA 4.0 | `VERIFIED`=2250 |
| `phase1_staging` | Local Phase 1 acquisition staging directory | pending acquisition-specific verification | `PENDING APPROVAL`=1 |
| `electrical_wiring_faults` | Electrical Wiring Faults Detection (recorded in cable_swap_external_report.md) | CC BY 4.0 as recorded in local report; verify at upstream source | `PENDING APPROVAL`=601 |
| `internal_test_images` | Mixed local internal/candidate images plus nested screw/transistor MVTec trees | mixed/undocumented except nested MVTec license.txt/readme.txt | `PENDING APPROVAL`=20, `RECORDED BUT NOT VERIFIED`=954, `REJECTED`=2, `UNKNOWN`=9066 |
| `roboflow_dataset` | Roboflow MSME-Defect-Detection v1 export (README.dataset.txt) | CC BY 4.0 as recorded in README.dataset.txt; verify upstream rights | `RECORDED BUT NOT VERIFIED`=360 |
| `industrial_test` | Local industrial evaluation image collection | not documented | `UNKNOWN`=72 |

## Key source-specific determinations

1. **MVTec AD (`datasets/`)** — `VERIFIED` (local `datasets/license.txt` and `datasets/readme.txt` present; **CC BY-NC-SA 4.0** non-commercial research license). Commercial deployment requires separate MVTec licensing. MVTec target defect pools for the 10 rare classes are exhausted.
2. **Internal `cable__combined` candidates (`test_images/cable/bad/test_combined_000..010`)** —
   - `test_combined_000..004, 006..010` (10 images + 10 paired `.bmp` masks): `PENDING APPROVAL` (documented as `APPROVED_INTERNAL` in `runs/mvtec/analysis/cable_combined_internal_review.md` and `phase1_acquisition_tracker.csv`, awaiting final integration approval; note these stems are already present in `datasets_yolo_masks`).
   - `test_combined_005` (image + paired `.bmp` mask): `REJECTED` (single bounding box fails multi-defect criteria).
   - All remaining non-nested `test_images/*/{good,bad}` files: `UNKNOWN` provenance/licensing.
3. **Electrical Wiring Faults (`external_datasets/electrical_wiring_faults/`)** — `PENDING APPROVAL` (300 images: 240 `train01`, 30 `val01`, 30 `test01`; local report `cable_swap_external_report.md` records Kaggle URL and CC BY 4.0, and automated screening flagged 50 `misrouted` PC-case wiring images as `STRONG`). **Do NOT map to MVTec `cable__cable_swap` without explicit user domain-shift approval.**
4. **DefectSpectrum (`runs/mvtec/analysis/defectspectrum_downloads/`, 756 non-cache downloaded files)** — `REJECTED` (`runs/mvtec/analysis/defectspectrum_screening_report.md` rejects all 252 `DS-VISION` screw/wood candidates for `WRONG_DEFECT` semantic mismatch; `DS-MVTec` is 100% duplicate-prone against MVTec AD). Not integrated into any training set.
5. **Roboflow (`roboflow_dataset/`)** — `RECORDED BUT NOT VERIFIED` (`README.dataset.txt` records `MSME-Defect-Detection` v1, CC BY 4.0, 120 images with 3x Roboflow augmentations).
6. **Industrial test (`industrial_test/`)** — `UNKNOWN` (72 `.png` files; no source or licence documentation in repository).
