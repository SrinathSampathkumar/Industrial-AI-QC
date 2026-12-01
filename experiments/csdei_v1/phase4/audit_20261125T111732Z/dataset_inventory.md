# Phase 4 — Dataset Inventory

**Generated (UTC):** 2026-11-25T11:23:50+00:00  
**Registered datasets:** 10  
**Existing datasets on disk:** 10  
**Total files inventoried:** 55409  

## File type breakdown across all registered datasets

| File kind | Count |
|---|---:|
| `annotation_label` | 13837 |
| `auxiliary_numpy` | 10955 |
| `cache` | 9 |
| `configuration` | 5 |
| `ground_truth_mask` | 5955 |
| `inspection_image` | 24604 |
| `metadata` | 44 |

## Registered datasets

| Dataset | Root | Exists | Inspection images | Masks | Labels | Config | NumPy | Cache | Metadata | Unreadable | Root digest |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `mvtec_ad_raw` | `datasets` | True | 5354 | 1258 | 0 | 0 | 0 | 0 | 32 | 0 | `7185f59ae145b175...` |
| `yolo_v2` | `datasets_yolo` | True | 1258 | 0 | 1258 | 1 | 1258 | 2 | 2 | 0 | `f9e2751ffbd74b6e...` |
| `yolo_masks` | `datasets_yolo_masks` | True | 9582 | 0 | 9582 | 1 | 9582 | 2 | 2 | 0 | `12dbfe8db0575143...` |
| `yolo_v3_balanced` | `datasets_yolo_balanced` | True | 1453 | 0 | 1453 | 1 | 0 | 2 | 0 | 0 | `6ed316faf2615e43...` |
| `yolo_v4_targeted` | `datasets_yolo_v4_targeted` | True | 1124 | 0 | 1124 | 1 | 0 | 1 | 0 | 0 | `9c2b7e163b86d8a8...` |
| `phase1_staging` | `datasets_v5_phase1` | True | 0 | 0 | 0 | 0 | 0 | 0 | 1 | 0 | `8c747a9a7a6d927d...` |
| `electrical_wiring_faults` | `external_datasets/electrical_wiring_faults` | True | 300 | 0 | 300 | 0 | 0 | 0 | 1 | 0 | `183d5cb152c588e5...` |
| `internal_test_images` | `test_images` | True | 5341 | 4697 | 0 | 0 | 0 | 0 | 4 | 0 | `8dc0470933210e0c...` |
| `roboflow_dataset` | `roboflow_dataset` | True | 120 | 0 | 120 | 1 | 115 | 2 | 2 | 0 | `7c365d93eb7e8dc1...` |
| `industrial_test` | `industrial_test` | True | 72 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | `83fd2bb0c91f78ac...` |

## Image split distribution by dataset

| Dataset | Split counts (inspection images) |
|---|---|
| `electrical_wiring_faults` | `test01`=30, `train01`=240, `val01`=30 |
| `industrial_test` | `UNASSIGNED`=72 |
| `internal_test_images` | `UNASSIGNED`=4548, `UNKNOWN`=793 |
| `mvtec_ad_raw` | `test`=1725, `train`=3629 |
| `roboflow_dataset` | `test`=5, `train`=105, `valid`=10 |
| `yolo_masks` | `train`=7621, `val`=1961 |
| `yolo_v2` | `train`=1008, `val`=250 |
| `yolo_v3_balanced` | `train`=1203, `val`=250 |
| `yolo_v4_targeted` | `train`=1124 |

## Structural notes

- `internal_test_images` (`test_images/`): 4,538 `.bmp` files under `*/{good,bad}/` are paired 256x256 uint8 masks (`ground_truth_mask`), not inspection images. Nested `screw/screw` and `transistor` subtrees mirror MVTec AD directory structures and are marked `UNKNOWN` split pending provenance resolution.
- `yolo_v2`, `yolo_masks`, and `roboflow_dataset` contain `.npy` sidecars (`auxiliary_numpy`) alongside images; these are explicitly separated from inspection images.
- `yolo_v4_targeted/data_v4.yaml` sets `val: C:/PROJECTS/Industrial-AI-QC/datasets_yolo/images/val` externally rather than hosting its own validation folder.
- `phase1_staging` (`datasets_v5_phase1/`) contains only `README.md` and zero images.
