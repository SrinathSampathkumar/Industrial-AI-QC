# Phase 6B Revision 1 — Quarantine Classification & YOLO Inventory Correction

**Generated (UTC):** 2026-11-25T16:27:59+00:00

## 1. Correction of Phase 6B Quarantine Report Terminology

Phase 6B inaccurately summarized `legacy_artifact_quarantine_report.csv` as '76 quarantined artifacts'.
Inspecting all rows shows:
- **Total rows in `legacy_artifact_quarantine_report.csv`:** **76**
  - **Prohibited in `CLEAN_RESEARCH` (`clean_research_permitted=False`):** **62**
    - `15` test-tuned `models/thresholds/thresholds.json#<cat>` entries
    - `15` test-fitted `models/scalers/<cat>_scaler.pkl` entries
    - `15` test-derived `models/patchcore/<cat>/metrics.json` entries
    - `15` secondary placeholder `models/patchcore/<cat>/threshold.json` entries
    - `1` drift-uncertain `models/patchcore/toothbrush/model.pt` (`UNCERTAIN_ARTIFACT_TOOTHBRUSH_K5_VS_K9_DRIFT`)
    - `1` excluded backup `models/patchcore/toothbrush_backup_k5/model.pt` (`EXCLUDED_BACKUP_ARTIFACT`)
  - **Eligible restricted PatchCore records (`clean_research_permitted=True`):** **14**
    - `14` non-toothbrush `models/patchcore/<cat>/model.pt` memory banks, strictly restricted to **threshold-free AUROC/AUPRO only under Protocol A1** (prohibited under Protocol A2 and Protocol B).

**Important rule:** No single global artifact count establishes protocol eligibility. Eligibility must be evaluated per `(artifact, protocol, use_case)` entry in `protocol_specific_artifact_eligibility.csv`.

## 2. Registry Checkpoint Counts (`canonical_model_registry.json`, 81 Checkpoints Total)

- **PatchCore checkpoints (56 total):** {'VALID_MEMORY_BANK_CHECKPOINT': 48, 'UNCERTAIN_ARTIFACT_TOOTHBRUSH_K5_VS_K9_DRIFT': 5, 'EXCLUDED_BACKUP_ARTIFACT': 3}
  - Quarantined/excluded PatchCore checkpoints: **8** (`5` toothbrush `k=5/k=9` drift + `3` `toothbrush_backup_k5` files).
  - Protocol A1 threshold-free-only non-toothbrush checkpoints (`model.pt` + lightning `.ckpt`): **48** (ALL **prohibited** under Protocol A2 and Protocol B).
- **YOLO artifacts (25 total):** {'EXCLUDED_BACKUP_ARTIFACT': 2, 'LEGACY_CONTAMINATED_SPLIT_70PCT_VAL_LEAKAGE': 5, 'VALID_CHECKPOINT_HISTORICAL_EXPERIMENT': 10, 'LEGACY_ROBOFLOW_10CLASS_MISMATCH_WITH_73CLASS_CONFIG': 3, 'VALID_CHECKPOINT_HISTORICAL_BASELINE': 1, 'VALID_PRETRAINED_BACKBONE_COCO': 4}
  - Historical `.pt` `LEGACY_PRE_CSDEI_SPLIT` checkpoints: **18** (ALL **prohibited** as Protocol B train/init/eval)
  - Historical `.onnx` Roboflow export: **1**
  - Excluded backup YOLO checkpoints: **2**
  - Generic COCO pretrained initializers (`coco_80`, `nc=80`): **4** (permitted ONLY as documented `generic_pretrained_initializer`, never as defect detectors)

## 3. Individual Inventory of All 18 Historical `.pt` `LEGACY_PRE_CSDEI_SPLIT` YOLO Checkpoints (+ Non-`.pt`/Backup/COCO Peers)

| # | Model ID | Path | Category (`nc`) | Eligibility | Protocol B Status | LEGACY_DEMO Status |
|---|---|---|---|---|---|---|
| 1 | `models__checkpoints__best_masks_v1.pt` | `models/checkpoints/best_masks_v1.pt` | `mvtec_73` (73) | `LEGACY_CONTAMINATED_SPLIT_70PCT_VAL_LEAKAGE` | `NOT_ELIGIBLE_CONTAMINATED_SPLIT` | `ELIGIBLE_LEGACY_DEMO_WITH_WARNING` |
| 2 | `models__checkpoints__best_v1.pt` | `models/checkpoints/best_v1.pt` | `mvtec_73` (73) | `VALID_CHECKPOINT_HISTORICAL_EXPERIMENT` | `NOT_ELIGIBLE_HISTORICAL_PRE_CSDEI` | `ELIGIBLE_LEGACY_DEMO_WITH_WARNING` |
| 3 | `runs__detect__runs__detect__runs__mvtec__yolo11s_mvtec73_v3_960__weights__best.pt` | `runs/detect/runs/detect/runs/mvtec/yolo11s_mvtec73_v3_960/weights/best.pt` | `mvtec_73` (73) | `VALID_CHECKPOINT_HISTORICAL_EXPERIMENT` | `NOT_ELIGIBLE_HISTORICAL_PRE_CSDEI` | `ELIGIBLE_LEGACY_DEMO_WITH_WARNING` |
| 4 | `runs__detect__runs__detect__runs__mvtec__yolo11s_mvtec73_v3_960__weights__last.pt` | `runs/detect/runs/detect/runs/mvtec/yolo11s_mvtec73_v3_960/weights/last.pt` | `mvtec_73` (73) | `VALID_CHECKPOINT_HISTORICAL_EXPERIMENT` | `NOT_ELIGIBLE_HISTORICAL_PRE_CSDEI` | `ELIGIBLE_LEGACY_DEMO_WITH_WARNING` |
| 5 | `runs__detect__runs__detect__runs__mvtec__yolo11s_mvtec73_v4_targeted__weights__best.pt` | `runs/detect/runs/detect/runs/mvtec/yolo11s_mvtec73_v4_targeted/weights/best.pt` | `mvtec_73` (73) | `VALID_CHECKPOINT_HISTORICAL_EXPERIMENT` | `NOT_ELIGIBLE_HISTORICAL_PRE_CSDEI` | `ELIGIBLE_LEGACY_DEMO_WITH_WARNING` |
| 6 | `runs__detect__runs__detect__runs__mvtec__yolo11s_mvtec73_v4_targeted__weights__last.pt` | `runs/detect/runs/detect/runs/mvtec/yolo11s_mvtec73_v4_targeted/weights/last.pt` | `mvtec_73` (73) | `VALID_CHECKPOINT_HISTORICAL_EXPERIMENT` | `NOT_ELIGIBLE_HISTORICAL_PRE_CSDEI` | `ELIGIBLE_LEGACY_DEMO_WITH_WARNING` |
| 7 | `runs__detect__runs__masks__yolo11n_masks_v1__weights__best.pt` | `runs/detect/runs/masks/yolo11n_masks_v1/weights/best.pt` | `mvtec_73` (73) | `LEGACY_CONTAMINATED_SPLIT_70PCT_VAL_LEAKAGE` | `NOT_ELIGIBLE_CONTAMINATED_SPLIT` | `ELIGIBLE_LEGACY_DEMO_WITH_WARNING` |
| 8 | `runs__detect__runs__masks__yolo11n_masks_v1__weights__last.pt` | `runs/detect/runs/masks/yolo11n_masks_v1/weights/last.pt` | `mvtec_73` (73) | `LEGACY_CONTAMINATED_SPLIT_70PCT_VAL_LEAKAGE` | `NOT_ELIGIBLE_CONTAMINATED_SPLIT` | `ELIGIBLE_LEGACY_DEMO_WITH_WARNING` |
| 9 | `runs__detect__runs__masks__yolo11n_masks_v1-2__weights__best.pt` | `runs/detect/runs/masks/yolo11n_masks_v1-2/weights/best.pt` | `mvtec_73` (73) | `LEGACY_CONTAMINATED_SPLIT_70PCT_VAL_LEAKAGE` | `NOT_ELIGIBLE_CONTAMINATED_SPLIT` | `ELIGIBLE_LEGACY_DEMO_WITH_WARNING` |
| 10 | `runs__detect__runs__masks__yolo11n_masks_v1-2__weights__last.pt` | `runs/detect/runs/masks/yolo11n_masks_v1-2/weights/last.pt` | `mvtec_73` (73) | `LEGACY_CONTAMINATED_SPLIT_70PCT_VAL_LEAKAGE` | `NOT_ELIGIBLE_CONTAMINATED_SPLIT` | `ELIGIBLE_LEGACY_DEMO_WITH_WARNING` |
| 11 | `runs__detect__runs__msme_defect_detection-3__weights__best.pt` | `runs/detect/runs/msme_defect_detection-3/weights/best.pt` | `roboflow_10` (10) | `LEGACY_ROBOFLOW_10CLASS_MISMATCH_WITH_73CLASS_CONFIG` | `NOT_ELIGIBLE_HISTORICAL_ROBOFLOW_MISMATCH` | `NOT_ELIGIBLE_ON_MVTEC_73_CLASS_ROUTES` |
| 12 | `runs__detect__runs__msme_defect_detection-3__weights__last.pt` | `runs/detect/runs/msme_defect_detection-3/weights/last.pt` | `roboflow_10` (10) | `LEGACY_ROBOFLOW_10CLASS_MISMATCH_WITH_73CLASS_CONFIG` | `NOT_ELIGIBLE_HISTORICAL_ROBOFLOW_MISMATCH` | `NOT_ELIGIBLE_ON_MVTEC_73_CLASS_ROUTES` |
| 13 | `runs__detect__runs__mvtec__yolo11n_mvtec73__weights__best.pt` | `runs/detect/runs/mvtec/yolo11n_mvtec73/weights/best.pt` | `mvtec_73` (73) | `VALID_CHECKPOINT_HISTORICAL_EXPERIMENT` | `NOT_ELIGIBLE_HISTORICAL_PRE_CSDEI` | `ELIGIBLE_LEGACY_DEMO_WITH_WARNING` |
| 14 | `runs__detect__runs__mvtec__yolo11n_mvtec73__weights__last.pt` | `runs/detect/runs/mvtec/yolo11n_mvtec73/weights/last.pt` | `mvtec_73` (73) | `VALID_CHECKPOINT_HISTORICAL_EXPERIMENT` | `NOT_ELIGIBLE_HISTORICAL_PRE_CSDEI` | `ELIGIBLE_LEGACY_DEMO_WITH_WARNING` |
| 15 | `runs__detect__runs__mvtec__yolo11s_mvtec73_v2-6__weights__best.pt` | `runs/detect/runs/mvtec/yolo11s_mvtec73_v2-6/weights/best.pt` | `mvtec_73` (73) | `VALID_CHECKPOINT_HISTORICAL_BASELINE` | `NOT_ELIGIBLE_HISTORICAL_TEST_EXPOSURE_NO_INIT` | `ELIGIBLE_LEGACY_DEMO_WITH_WARNING` |
| 16 | `runs__detect__runs__mvtec__yolo11s_mvtec73_v2-6__weights__last.pt` | `runs/detect/runs/mvtec/yolo11s_mvtec73_v2-6/weights/last.pt` | `mvtec_73` (73) | `VALID_CHECKPOINT_HISTORICAL_EXPERIMENT` | `NOT_ELIGIBLE_HISTORICAL_PRE_CSDEI` | `ELIGIBLE_LEGACY_DEMO_WITH_WARNING` |
| 17 | `runs__detect__runs__mvtec__yolo11s_mvtec73_v3_balanced__weights__best.pt` | `runs/detect/runs/mvtec/yolo11s_mvtec73_v3_balanced/weights/best.pt` | `mvtec_73` (73) | `VALID_CHECKPOINT_HISTORICAL_EXPERIMENT` | `NOT_ELIGIBLE_HISTORICAL_PRE_CSDEI` | `ELIGIBLE_LEGACY_DEMO_WITH_WARNING` |
| 18 | `runs__detect__runs__mvtec__yolo11s_mvtec73_v3_balanced__weights__last.pt` | `runs/detect/runs/mvtec/yolo11s_mvtec73_v3_balanced/weights/last.pt` | `mvtec_73` (73) | `VALID_CHECKPOINT_HISTORICAL_EXPERIMENT` | `NOT_ELIGIBLE_HISTORICAL_PRE_CSDEI` | `ELIGIBLE_LEGACY_DEMO_WITH_WARNING` |

Additional non-`.pt`/backup/COCO YOLO entries:

- `runs__detect__runs__msme_defect_detection-3__weights__best.onnx` (`runs/detect/runs/msme_defect_detection-3/weights/best.onnx`): `HISTORICAL_ROBOFLOW_10CLASS_DETECTOR` — Protocol B=`NOT_ELIGIBLE_HISTORICAL_ROBOFLOW_MISMATCH`, `LEGACY_DEMO`=`NOT_ELIGIBLE_ON_MVTEC_73_CLASS_ROUTES`
- `models__checkpoints__best_epoch9_backup.pt` (`models/checkpoints/best_epoch9_backup.pt`): `EXCLUDED_BACKUP_ARTIFACT` — Protocol B=`EXCLUDED_BACKUP_ARTIFACT`, `LEGACY_DEMO`=`EXCLUDED_BACKUP_ARTIFACT`
- `models__checkpoints__last_epoch9_backup.pt` (`models/checkpoints/last_epoch9_backup.pt`): `EXCLUDED_BACKUP_ARTIFACT` — Protocol B=`EXCLUDED_BACKUP_ARTIFACT`, `LEGACY_DEMO`=`EXCLUDED_BACKUP_ARTIFACT`
- `yolo11n.pt` (`yolo11n.pt`): `GENERIC_PRETRAINED_INITIALIZER_COCO80` — Protocol B=`ELIGIBLE_GENERIC_INITIALIZER_ONLY`, `LEGACY_DEMO`=`NOT_ELIGIBLE_GENERIC_COCO_NOT_DEFECT_DETECTOR`
- `yolo11s.pt` (`yolo11s.pt`): `GENERIC_PRETRAINED_INITIALIZER_COCO80` — Protocol B=`ELIGIBLE_GENERIC_INITIALIZER_ONLY`, `LEGACY_DEMO`=`NOT_ELIGIBLE_GENERIC_COCO_NOT_DEFECT_DETECTOR`
- `yolo26n.pt` (`yolo26n.pt`): `GENERIC_PRETRAINED_INITIALIZER_COCO80` — Protocol B=`ELIGIBLE_GENERIC_INITIALIZER_ONLY`, `LEGACY_DEMO`=`NOT_ELIGIBLE_GENERIC_COCO_NOT_DEFECT_DETECTOR`
- `yolov8n.pt` (`yolov8n.pt`): `GENERIC_PRETRAINED_INITIALIZER_COCO80` — Protocol B=`ELIGIBLE_GENERIC_INITIALIZER_ONLY`, `LEGACY_DEMO`=`NOT_ELIGIBLE_GENERIC_COCO_NOT_DEFECT_DETECTOR`
